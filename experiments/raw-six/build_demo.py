"""Assemble a self-contained local lab. No external scripts or data requests."""
import base64
import json
from pathlib import Path
import sys
import numpy as np
import reach, text, world
from pcm import WORDS

HERE = Path(__file__).resolve().parent
MODELS = HERE/'models'
RESULTS = HERE/'results'


def b64(path):
    return base64.b64encode(path.read_bytes()).decode('ascii')


def build(folder):
    payload = {}
    rgbs, target = reach.test_data()
    payload['reach'] = dict(rgb=rgbs[:20].round(10).reshape(20,64,3).tolist(),
                            target=target[:20].tolist(),
                            gates=np.load(MODELS/'reach.npz')['gates'].tolist())
    with np.load(MODELS/'world.npz') as data:
        a, actions, targets = world.episodes()
        payload['world'] = dict(start=a[:30].tolist(), actions=actions[:30].tolist(),
                                target=targets[:30].tolist(), modes=data['modes'].tolist(),
                                turns=data['turns'].tolist(), frames=world.frames().reshape(256,-1).tolist())
    with np.load(MODELS/'text.npz') as table:
        m = dict(table)
        chars = str(m['vocab'])
    payload['text'] = {}
    samples = json.loads((RESULTS/'text.json').read_text())['samples']
    for prompt,lines in samples.items():
        p = text.distribution(m,prompt)
        top = np.argsort(-p)[:6]
        payload['text'][prompt] = dict(lines=lines,chars=[chars[j] for j in top],p=p[top].tolist())
    clips = HERE.parent/'projections/speech/clips'
    scores = np.load(RESULTS/'voice.npz')
    audio = []
    for row in json.loads((clips/'manifest.json').read_text()):
        i = row['test_index']
        audio.append(dict(id=i,y=int(scores['truth'][i]),p=scores['p'][i].tolist(),
                          wav=b64(clips/f'{i}.wav')))
    payload['voice'] = dict(words=WORDS,audio=sorted(audio,key=lambda d:d['y']))
    payload['movies'] = {name:b64(folder/f'{name}.mp4') for name in ('go2','revo3','movie')}
    data = json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    page = (HERE/'view.html').read_text()
    (folder/'demo.html').write_text(page.replace('__DATA__',data))


if __name__=='__main__':
    build(Path(sys.argv[1]))
