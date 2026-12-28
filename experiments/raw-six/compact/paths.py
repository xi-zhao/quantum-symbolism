"""Use the original tasks, public model archives and test splits without modifying them."""
from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
MODELS = HERE/'models'
RESULTS = HERE/'results'


def record(name):
    return json.loads((PARENT/'results'/f'{name}.json').read_text())


def save_json(name, value):
    with (RESULTS/f'{name}.json').open('w') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def archive(name):
    with np.load(PARENT/'models'/f'{name}.npz') as p:
        return dict(p)
