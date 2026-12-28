#!/usr/bin/env bash
# Supply the Keras mnist.npz file. Optional second argument selects the output directory.
set -euo pipefail
data=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m refit)
if [[ $# -gt 1 ]]; then out=$(realpath -m "$2"); fi
mkdir -p "$out/results"
cd "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for mod in spin edge; do
  g++ -O3 -march=native -mprefer-vector-width=512 -ffast-math -fopenmp -fPIC -shared "$here/$mod.cpp" -o "$mod.so"
done
for option in "same same" "s1 rowcol" "xyz xyz"; do
  read -r key layout <<<"$option"
  python "$here/train.py" "$data" "$key.npz" --order "$layout" | tee "$key.log"
done
for key in e4 e4a; do
  augopt=""
  if [[ "$key" == e4a ]]; then augopt="--aug"; fi
  python "$here/train.py" "$data" "$key.npz" --lib ./edge.so --dual --init .006 --lr .00065 --beta 8 --epochs 24 --pairs HVDR $augopt | tee "$key.log"
done
for aug in 0 1; do
  python "$here/mlp.py" "$data" 45 "$aug" "net$aug.npz" | tee "net$aug.log"
done
python "$here/check_training.py" "$data" same.npz s1.npz xyz.npz e4.npz e4a.npz
PYTHONPATH="$here" python - "$data" <<'PY'
import sys
from pathlib import Path
from evaluate import load,assess
raw=load(sys.argv[1])
for name in ['same','s1','xyz','e4','e4a','net0','net1']:
    assess(name,Path('.'),Path('results'),raw['x_test'],raw['y_test'].astype(int))
PY
