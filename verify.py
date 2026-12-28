"""Offline replication of the compact MNIST result and checks for the other experiments."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O or PYTHONOPTIMIZE. The experiments use assertions.")
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parent
EX = ROOT / "experiments"
SHORT = EX / "short-qubit"


def run(script, *args, cwd=None):
    path = EX / script
    result = subprocess.run(
        [sys.executable, "-B", str(path), *args], cwd=cwd or path.parent,
        stdout=subprocess.PIPE, text=True, check=True,
    )
    return result.stdout.strip()


def archives():
    for name in ("short-qubit", "raw-qubit", "pixel-flips"):
        folder = EX / name
        for row in (folder / "SHA256SUMS").read_text().splitlines():
            expected, filename = row.split(maxsplit=1)
            path = folder / filename
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    print("OK  Three MNIST archives match their SHA-256 manifests.")


def digits():
    sys.path.insert(0, str(SHORT))
    from circuit import compact, dimensions, predict, qasm
    from evaluate import catalog, test_set, wires
    sys.path.pop(0)

    x, y = test_set()
    assert x.shape == (10000, 28, 28)
    models = catalog()
    results = SHORT / "results"
    with (results / "scores.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with np.load(results / "predictions.npz") as saved:
        assert len(rows) == len(models) == 134
        assert {r["name"] for r in rows} == set(models)
        np.testing.assert_array_equal(y, saved["y"])
        for row in rows:
            pred = saved[row["name"]]
            assert pred.shape == y.shape and (pred < 10).all()
            assert int(row["correct"]) == (pred == y).sum(), row["name"]
        passing = [r for r in rows if int(r["correct"]) > 9500]
        assert min(int(r["max_after_simplifying"]) for r in passing) == 110
        print("OK  134 archived prediction vectors agree with the score table.", flush=True)

        # Re-run the actual compact gate sequences. No stored scores enter inference.
        for name, cap, total, pixels, correct in [
            ("scan110", 110, 1097, 502, 9501),
            ("pair97", 580, 5800, 435, 9514),
            ("scan784", 784, 7840, 784, 9558),
        ]:
            compiled = [compact(g) for g in wires(name, models[name])]
            info = dimensions(compiled)
            assert (info["max_gates"], info["gates"], info["union"]) == (cap, total, pixels)
            for c, gates in enumerate(compiled):
                file = results / "qasm" / name / f"c{c}.qasm"
                assert file.read_text() == qasm(gates, x[0]), file
            probabilities, error = predict(compiled, x)
            guess = probabilities.argmax(axis=1)
            np.testing.assert_array_equal(guess, saved[name])
            assert (guess == y).sum() == correct and error < 1e-10
            print(f"OK  {name}: {correct}/10000, {cap} gates max, {total} total.", flush=True)


def scenes():
    for folder, script, filename, counts in [
        ("vla", "pick.py", "pick_eval.json", ("correct", "targets", "finite", "fixed", "rgb_rule")),
        ("jepa", "predict.py", "future.json", ("correct", "episodes", "still")),
    ]:
        with tempfile.TemporaryDirectory() as tmp:
            run(f"{folder}/{script}", cwd=tmp)
            actual = json.loads((Path(tmp) / filename).read_text())
        expected = json.loads((EX / folder / filename).read_text())
        assert all(actual[key] == expected[key] for key in counts)
        print(f"OK  {folder}: {actual['correct']}/{actual[counts[1]]} on regenerated scenes.")


def samples():
    from experiments.control import dog, hand_quant
    from experiments.language.sample import Verse
    from experiments.video import light

    rng = np.random.default_rng(12)
    parameters = np.load(EX / "control/gait.npy")
    for t in np.linspace(0, 8, 100):
        q, v = rng.normal(size=(2, 7)) * 0.03
        args = (t, q, v, parameters)
        np.testing.assert_allclose(dog.target(*args, True), dog.target(*args), atol=1e-14, rtol=0)
        np.testing.assert_allclose(hand_quant.quantum(t), hand_quant.original(t), atol=1e-14, rtol=0)
    print("OK  Go2 and Revo3 controls match the trigonometric formulas at 100 times.")

    model = Verse()
    for text in ("明", "明月", "春風", "白雲"):
        p = model.probabilities(text)
        last = model.idx[text[-1]]
        h = model.counts[last] + 34 * model.prior / model.prior.sum()
        if len(text) == 2:
            row = model.row.get(model.idx[text[0]] * len(p) + last)
            if row is not None:
                h = model.triples[row] + 18 * h / h.sum()
        np.testing.assert_allclose(p, h / h.sum(), atol=1e-8, rtol=2e-6)
    print("OK  Language: controlled rotations agree with smoothed character frequencies.")

    with np.load(EX / "video/loop_parameters.npz") as params:
        omega = params["omega"].astype(float)
        mass, phase = params["weight"], params["phase"]
    size = np.array([light.n, light.h, light.w])
    points = rng.integers(size, size=(5, 3))
    rgb = light.statevector(points, omega, mass, phase)
    for point, value in zip(points, rgb):
        angle = phase + 2 * np.pi * (omega @ (point / size))[:, None]
        np.testing.assert_allclose(value, (mass * np.cos(angle)).sum(0), atol=1e-10, rtol=0)
    print("OK  Video: 5 RGB probes agree with direct Fourier evaluation.")


if __name__ == "__main__":
    archives()
    digits()
    assert len(run("pixel-flips/audit.py").splitlines()) == 4
    print("OK  All four discrete searches replay to the saved weights.")
    print(run("projections/audit.py"))
    scenes()
    samples()
    print("Offline verification passed.")
