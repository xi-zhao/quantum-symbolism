#!/usr/bin/env bash
# Refit the selected schedules only. Existing archived weights are not read.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
data="$(realpath "$1")"
out="$(realpath -m "$2")"
shift 2
if [ "$#" -eq 0 ];then set -- bin binaug grid gridaug;fi
if [ -e "$out" ];then echo "Choose a new output folder" >&2;exit 1;fi
mkdir -p "$out/models" "$out/results"
cd "$out"
export PYTHONPATH="$here" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
g++ -O3 -march=native -mprefer-vector-width=512 -ffast-math -fopenmp-simd -fPIC -shared "$here/search.cpp" -o search.so
python "$here/check_search.py" ./search.so
python - "$data" "$here" "$@" <<'PY'
import json,sys,subprocess
from pathlib import Path
_,data,here,*names=sys.argv
scripts=Path(here)
config={'bin':'bin','binaug':'binaug','grid':'validation/slow','gridaug':'validation/slowaug'}
for name in names:
    log=scripts/'logs'/(config[name]+'.log')
    s=json.loads(log.read_text().splitlines()[0])
    cmd=[sys.executable,str(scripts/'train.py'),data,'models/'+name+'.npz',
         '--seed',str(s['seed']),'--scale',str(s['init_scale']),'--cap',str(s['cap']),
         '--plan',json.dumps(s['plan'])]
    with open(name+'.log','w') as out:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as p:
            for line in p.stdout:
                out.write(line)
                print(name,line,end='',flush=True)
            if p.wait():raise SystemExit(p.returncode)
from audit import replay
for name in names:
    report,packed=replay(Path('models'),name)
    Path('models',name+'.bin').write_bytes(packed)
    print(report)
from evaluate import load,assess
d=load(data)
for name in names:
    assess(name,Path('models'),Path('results'),d['x_test'],d['y_test'].astype(int))
PY
