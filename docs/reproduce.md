# 如何复核

下列命令都从仓库根目录启动。验证环境为 Python 3.12、NumPy 2.3.5。基础核验在 CPU 上完成，无需联网、账户或量子 SDK。保留 Python 的断言检查，请使用默认解释器设置。

## 一条命令覆盖什么

```sh
python verify.py
```

- 核对三个原始像素实验的 SHA-256 清单。在 134 个候选上逐项统计保存的预测。把 110、580、784 门三组权重转为化简后的门序列，重算全部一万张测试图，比较预测、门数、像素数及首张图的三十个 OpenQASM 文件。
- 回放四份离散搜索记录，从初值恢复每个权重。验证 500 字节程序的打包与翻转记录，核对语音两种模型在 2,567 条录音上的存档分数，并从 10 条原始 WAV 重算前端和读出。
- 重新拟合 VLA 和 JEPA 的合成任务。分别对机器人三角公式、语言条件频率与视频傅里叶和做小规模数值核对。更完整的物理仿真和重训命令见下文。

## 全量重算 MNIST

```sh
python experiments/short-qubit/evaluate.py
python experiments/pixel-flips/verify.py
python experiments/raw-qubit/verify.py
```

第一行逐门重算 134 个冻结候选，共 134 万次十分类预测。后两行重算四个无梯度模型、五个 Adam 线路模型和两个 ReLU 对照。测试图片都取自本地 HTML。对照同一测试集反复使用，跨行差距属于描述性结果。

要从头训练，先另取 [MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) 放到仓库根目录。110 门搜索还需要 Linux 与 g++，复验环境为 g++ 14。输出使用新的子目录。脚本保留了训练细节，机器和编译器差异可能改变离散搜索路径。

```sh
mkdir -p runs
python experiments/short-qubit/refit.py mnist.npz runs/refit-110 scan110
```

[压缩实验](../experiments/short-qubit/) · [无梯度训练](../experiments/pixel-flips/) · [Adam 对照](../experiments/raw-qubit/) · [语音和 500 字节程序](../experiments/projections/)

## 其他方向

在新的工作目录复现实验，保留归档文件。续写、训练诗句、桌面选点及周期世界预测只需 NumPy。

```sh
python experiments/language/sample.py 明月
mkdir -p runs/demo
cd runs/demo
python ../../experiments/language/verse.py
python ../../experiments/vla/pick.py
python ../../experiments/jepa/predict.py
```

| 可选实验 | 额外环境 | 输入 |
|---|---|---|
| [OpenQASM 校验](../experiments/projections/) | Qiskit 2.2.3 | `check_qasm.py` 使用归档中的样例 |
| [语音重训](../experiments/projections/) | NumPy | Speech Commands v0.01 完整压缩包，约 1.49 GB |
| [机器人仿真](../experiments/control/) | MuJoCo 3.3.7 | 两个固定版本的场景，详见该目录 |
| [视频重建](../experiments/video/) | SciPy 1.17.0 | 脚本自行生成光结。可选视频导出另需 Pillow 13 与 FFmpeg |

## 收录新算法

先给一个能从输入走到预测的例子。记录门序列或等价公式、数据划分、训练中使用的教师与优化方法、经典预处理及读出。报告比特数时同时写明设置数、制备成本、门数和采样口径。至少放一个可重跑的对照，包括比线路更好的结果。来源见 [NOTICE](../NOTICE.md)。
