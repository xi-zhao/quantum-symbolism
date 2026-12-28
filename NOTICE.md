# Sources and rights · 来源与许可

本仓库暂未为原创部分指定统一的开源许可证。第三方作品保留原作者的许可与署名。The original work has no project-wide license yet. Third-party material retains its respective terms.

## Data and assets

- **MNIST**　Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The offline demonstrations embed the official 10,000 test images and labels from the [Keras distribution](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). [Dataset reference and terms](https://www.tensorflow.org/datasets/catalog/mnist). The training images are external.
- **Speech Commands v0.01**　Pete Warden / Google. [Paper](https://arxiv.org/abs/1804.03209) · [Dataset](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ten [WAV samples](experiments/projections/speech/clips/) are unmodified recordings renamed by test index. The [manifest](experiments/projections/speech/clips/manifest.json) lists their original paths. Scores, labels and derived parameters are stored separately.
- **Chinese poetry**　[JackeyGao and contributors](https://github.com/chinese-poetry/chinese-poetry/tree/b8594f81a89752241442f2ce267d6f66f96704ee) · [MIT notice](experiments/language/poetry.txt). `tang5.txt.gz` contains the sorted unique five-character lines extracted from `poet.tang.0.json` through `poet.tang.19000.json` in steps of 1,000.
- **Revo3**　[Lixin Xu, revo3-heuristic-learning](https://github.com/DavidLXu/revo3-heuristic-learning/tree/02a6f6889383f280f6ab8ff1b3fbbaef496f2983), including dynamics adapted from BrainCoTech. [MIT notice](experiments/control/LICENSE-revo3). We reused the controller seed, compared its trigonometric and single-qubit forms and rendered the simulated hand.
- **Go2**　[Unitree Go2 in MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2) · [Unitree notice](experiments/control/LICENSE-go2). The illustration uses a custom camera and distance markers. Both robot scenes are downloaded separately.

## Inspiration and methods

- [Jiayi Weng](https://trinkle23897.github.io/beating-neural-nets/) and [Eugenio](https://x.com/ke_vgeniy/status/2137493021813768583) inspired the format of the challenge. The featured pixel-to-gate models have their own weights.
- [Miles Cranmer's MNIST experiment](https://x.com/MilesCranmer/status/2137236204248764563) inspired the difference and Fourier features in [projections](experiments/projections/). Its speech features use an energy-alignment idea credited to LotusDecoder.
- [Data re-uploading for a universal quantum classifier](https://arxiv.org/abs/1907.02085) and [The effect of data encoding on the expressive power of variational quantum-machine-learning models](https://arxiv.org/abs/2008.08605) give background on data-dependent rotations.
- [Uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010) and [Householder reflections](https://arxiv.org/abs/2006.00016) give background on state preparation and circuits for isometries.
- [OpenVLA](https://github.com/openvla/openvla), [V-JEPA 2](https://github.com/facebookresearch/vjepa2) and [NeRV](https://arxiv.org/abs/2110.13903) inform the task choices. The small experiments here use no weights from these models.
