# Quantum Symbolism

[中文](README.md) · [Interactive lab](experiments/short-qubit/demo.html) · [OpenQASM](experiments/short-qubit/results/qasm/scan110/c7.qasm) · [All 134 results](experiments/short-qubit/results/scores.csv)

> **[Six new one-qubit experiments](experiments/raw-six/README.en.md)** use raw samples, tokens, pixels and sensors with derivative-free training. [Offline lab](experiments/raw-six/demo.html) · [Reproduce](experiments/raw-six/REPRODUCE.md)

> [Gate-count study](experiments/raw-six/compact/) · [51 measured candidates](experiments/raw-six/compact/budgets.csv) · [Compact robot replays](experiments/raw-six/compact/demo.html)

**Can one qubit read a handwritten digit directly from pixels with 110 rotations per class?**

On the official MNIST test set, the shortest passing candidate got **9,501 out of 10,000** right. One image over 95%. With 1,000 shots per class, it dropped to **94.83%** on average.

Reset the same qubit ten times, once per class. Each gate reads at most one raw grayscale value. Run the gates in order and pick the class with the highest probability of measuring 1. The ten settings together use 1,097 logical rotations and touch 502 distinct pixels. The gate counts exclude state preparation, measurement and repeated shots.

```text
theta[k] = w[k] * pixel[i[k]] / 255 + b[k]
|0> ── Ry(theta[1]) ── Ry(theta[2]) ── ... ── Rx(theta[110]) ── P(1)
```

| Circuit | Max rotations per class | Per image | Ideal accuracy | 1,000 shots per class |
|---|---:|---:|---:|---:|
| [Shortest observed pass](experiments/short-qubit/results/scan110.json) | 110 | 1,097 | 95.01% | 94.83% |
| [No teacher](experiments/short-qubit/results/scan400.json) | 400 | 3,979 | 95.68% | 95.59% |
| [Keep commutators](experiments/short-qubit/results/pair97.json) | 580 | 5,800 | 95.14% | 95.03% |
| [Every pixel for every class](experiments/short-qubit/results/scan784.json) | 784 | 7,840 | 95.58% | 95.57% |

Discrete search compares losses directly. The 110-gate candidate used probabilities from a longer, gradient-free teacher circuit during training. We compared 97 frozen candidates, then filled 37 gaps in the sweep. The test set was reused to locate the crossing. The result gives an observed budget, with no proof of optimality. All results use classical simulation. A single qubit admits a cheap three-component Bloch-vector simulation. These experiments establish no quantum advantage.

## Reproduce offline

From a checkout with Python 3.12, run

```sh
python -m pip install -r requirements.txt
python verify.py
python experiments/short-qubit/evaluate.py
```

The first Python script checks the saved predictions for all budgets and simulates three compact circuits on all 10,000 images. The second recomputes all 134 candidates. To inspect individual gates and mistakes, download [demo.html](experiments/short-qubit/demo.html) and open it locally in a modern browser. The interactive controls are in Chinese.

## More experiments

- [One-qubit discrete training](experiments/pixel-flips/) reaches 98.10% with 16,848 rotations per class. The [Adam control](experiments/raw-qubit/) reaches 98.42%.
- [Speech Commands and digit recognition](experiments/projections/) compare small neural and orthogonal heads using identical classical features. The 8-qubit head gets 2,190 of 2,567 utterances right, the ReLU head 2,174. Both use Adam.
- [Character generation](experiments/language/) uses controlled rotations to prepare a smoothed character distribution learned from Chinese poetry.
- [VLA](experiments/vla/) chooses a target pixel given a color command. [JEPA-style prediction](experiments/jepa/) predicts a latent state after 12 actions in a small periodic world.
- [Embodied control](experiments/control/) uses analytic single-qubit readouts for a legged robot and a hand in MuJoCo. [Video reconstruction](experiments/video/) evaluates a periodic field on held-out frames, scoring 28.54 dB against 28.66 dB for linear interpolation.

[Reproduction notes](docs/reproduce.md) · [Data, credits and licenses](NOTICE.md)
