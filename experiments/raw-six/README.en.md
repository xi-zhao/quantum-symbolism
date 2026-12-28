# One qubit, six raw-input experiments

[中文](README.md) · [Download the offline demo](demo.html) · [Gate examples](qasm/) · [Reproduction notes](REPRODUCE.md)

[Follow-up compression study](compact/) · [All 51 measured candidates](compact/budgets.csv) · [Offline comparison and robot replays](compact/demo.html)

Every run starts in |0⟩. A gate takes one raw scalar or one discrete symbol at a time. The same wire can be reset for additional classes, pixels, actions or next-token bits. Training uses finite proposals, enumeration or population search. All results are CPU simulations, with no gradient descent, neural feature extractor or trained classical readout.

| Task | Main measurement | Control or limitation |
|---|---|---|
| [Speech](results/voice.json) | 1,349 / 2,567 on the ten-command split, 52.55% | 8.88% without inter-sample phase gates. About 177 million rotations per clip across ten settings. |
| [Character prediction](results/text.json) | Perplexity 473.84 on 20,000 next characters | 468.73 using just two context tokens in a post-training ablation. About 1.98 million stored rotation angles. |
| [Visual commands](results/reach.json) | 3,000 / 3,000 target pixels | The RGB maximum rule also gets all examples right. Three fixed commands, no physical grasp. |
| [Latent prediction](results/world.json) | 1,000 / 1,000 twelve-step endpoints | Periodic grid, known reference images, 512 settings per prediction. |
| [Embodied control](results/go2.json) | Go2 traveled 15.81 m on average over 8 seconds. [Revo3](results/revo3.json) kept the ball in bounds in 10 / 10 trials. | With all sensors clamped at rest, Go2 completed 0 / 20 trials. Both tasks use MuJoCo. |
| [Video interpolation](results/movie.json) | 28.59 dB across 48 held-out frames | Linear interpolation scored 28.66 dB. This is one periodic video. |

The speech simulator inserts an Rx rotation per PCM sample and fixed phase rotations between samples. It caches pulse axes and uses a weak-echo approximation for training proposals. Full noncommuting echoes determine validation and test predictions. The language model uses a raw character vocabulary and prefix-conditioned rotation tables. The world task learns changes to an image representation from pairs of frames and actions. The robot policies convert Z expectations directly to actuator units. The video interpolator reads nearby RGB samples at fixed addresses, and outputs P(1) as the color value.

Run from the repository root with Python 3.12 and NumPy 2.3.5.

```sh
python experiments/raw-six/check.py
python experiments/raw-six/text.py 明月
```

The [offline checks](check.py) cover all character targets, visual commands and world episodes, ten raw speech clips plus the entire saved test score table, archived actuator commands and 500 video probes. Add `--qiskit` with Qiskit 2.2.3 for the 18 sample circuits. See [reproduction steps](REPRODUCE.md) for the full speech archive and optional simulation assets.

One qubit describes width. It leaves the depth, number of settings, sampling budget and classical parameter storage unconstrained. These experiments establish no hardware speedup or quantum advantage.
