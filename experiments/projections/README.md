# 神经网络和量子线路做同一份题

[离线手写试玩](challenge.html) · [量子线路的语音样例](qasm/no.qasm) · [500 字节分类器](mnist500.py)

这两个实验问同一个问题。让小型神经网络和量子线路使用相同的经典特征，两者在标准测试集上的表现有多接近？

## 看结果

| 测试集 | 经典神经网络 | 量子线路，理想概率 | 净差，量子减经典 |
|---|---:|---:|---:|
| Speech Commands v0.01 十词，2,567 条 | 2,174，84.69% | 8 比特，2,190，85.31% | +16 条 |
| MNIST 十类，10,000 张 | 9,815，98.15% | 7 比特，9,794，97.94% | −21 张 |

“净差”指正确总数之差。语音中只有线路答对 84 条，只有网络答对 68 条。数字中只有线路答对 63 张，只有网络答对 84 张。按样本做双侧精确 McNemar 检验，两个 p 值约为 0.224 和 0.099。语音还存在同一说话人多条录音的相关性。结论限于本次小型基线与标准测试集的描述性对照，未证明性能优越或统计等效。

## 量子线路具体做了什么

- MNIST 输入使用 Miles Cranmer 公开短程序的图像差分及逆实傅里叶变换思路，取 102 个分量，L2 归一化。语音输入用 50 个 20 ms 窗、18 个频带和能量分位对齐，组成 183 维单位向量。两边使用一样的固定经典处理，训练过程独立，不传入另一模型的分类结果。
- 经典模型是 102 → 18 → 10 或 183 → 19 → 10 的单隐层 ReLU，分别为 2,044 和 3,696 个实参数。没有使用 CNN、大模型或预训练权重。
- 量子输入向量补零至 128 或 256 维，作为振幅。每个模型学习 20 个正交实向量，对应 2,040 或 3,660 个实系数。正交性约束了自由度。相近系数数目不代表相同存储量、自由度或计算开销。
- 通过 20 个 Householder 反射将学习到的方向映射到前 20 个基态，每两个基态的概率之和给出一个类别分数。最大分对应预测。没有神经网络读出。全部测试输入都通过由基本门合成的共用幺正矩阵计算，另与经典等价公式逐项核对。QASM 文件额外包含各自样例的输入制备和末端测量。
- 两类模型都用经典 Adam 训练 46 轮，批量 512。每类使用 0、42、45、2026 四个种子，各自按验证集准确数选定，平局取第一个。神经网络和正交优化采用各自的学习率。MNIST 用训练集前 54,000 张拟合、后 6,000 张选型。语音使用官方划分，18,538 条训练、2,577 条验证、2,567 条测试，训练与测试说话人无交集。仅评估 yes、no、up、down、left、right、on、off、stop、go 十个词。此前同一项目的其他模型用过相同测试集。
- 本次基本门分解含输入制备，7 比特使用 7,686 个 CNOT，8 比特使用 15,494 个。概率来自经典模拟。每个样本只抽 1,000 次时，未映射的基态仍消耗次数。40 次重复平均准确率为 97.50% 和 84.12%。计算量、硬件噪声和数据制备成本均不能从比特数直接推断。没有量子真机实测或量子优势结论。

## 另一个实验，1 比特和 500 字节

[Python 程序](mnist500.py) · [逐次翻转记录](trace.json)

同一套 102 维数字特征。每个类别有两组 102 个 ±0.5 权重。这 2,040 个符号各占一位，按每字符 6 位编码为 340 个可打印字符。另外 160 字节是程序，合计 500 个 ASCII 字节，含行尾 LF。Python、NumPy、训练器、输入图像、量子硬件控制指令不在字节数内。

每个类别从 |0⟩ 开始，先按输入特征及对应符号执行 102 次 X 旋转，再做 102 次 Y 旋转。连续同轴旋转可合并成 Rₓ(a)、Rᵧ(b)。测到 1 的概率为 (1 − cos(a)cos(b))/2。比较十个设置的概率，取最大值。宽度为一个量子比特，各类需要独立设置与重复测量。短程序使用这个解析式的等价排序。compare.py 在所有图上逐门执行未合并的单比特旋转，verify.py 又核对了短程序和两门复振幅模拟。

最终无反向传播的版本从随机符号开始，逐位尝试翻转。三阶段分别采用 18,000、54,000、54,000 张训练图，接受训练交叉熵下降的修改，共尝试 34,680 次、接受 1,639 次。开发阶段比较过特征长度、权重位数、初始化和损失尺度，也跑过使用 Adam 的其他模型。最终程序从固定随机种子 0 重训，无需加载已有模型参数。源码中的 gradient 是图像差分。训练完成后才对保存的更新轨迹计算测试集曲线。测试正确数从 846 升到 9,653。每类 256 次采样时平均约 95.39%。这个结果与 7 比特分类器单独报告。

## 复核

下载解压后在本目录运行。Python 3.12.14、NumPy 2.3.5。网页无需服务器，用支持 DecompressionStream 的现代浏览器打开。网页内含全部测试数字、参数与回放数据，手写图片在本机处理。网页重新计算的两种模型结果已与 Python 在全部 10,000 张图上逐一比对。

```sh
python audit.py
python check_qasm.py
python openers.py
```

第一条仅需 NumPy，离线核对统计、位翻转和 10 条样例原声。后两条额外用 Qiskit 2.2.3 的 Statevector，移除末端测量后求概率。check_qasm.py 离线跑 12 个文件，openers.py 另外重建两个片头样例。后者不传路径时读取本目录 mnist.npz，找不到会从 Keras 下载到内存。qiskit.log、openers.log 为本次输出。Qiskit 核对覆盖导出的代表样例。完整测试集使用 NumPy 模拟。

- [no.qasm](qasm/no.qasm) 对应 [原始 NO](speech/clips/258.wav)。[digit8.qasm](qasm/digit8.qasm) 对应第 1,320 张 MNIST 测试图。这两个文件可直接读入 OpenQASM 2.0 模拟器。读取位串时 q[0] 是最低有效位，结果 0 和 1 对应第 0 类，2 和 3 对应第 1 类，依此类推。20 及以上不投票。可用多次采样估计，单次测量不直接给出类别。
- qasm/seven.qasm 和 qasm/one_0.qasm 至 one_9.qasm 对应 MNIST 测试集首图。speech/eight.qasm 对应本次十词测试序列的首条录音，真值 yes，模型判成 left。样例按原始数据顺序选取。
- comparison.json、speech/speech.json、results.json 保存结果。answers.npz、speech/heard.npz 保存逐题分数和真值。目录中的 heads.npz 和 speech/heads8.npz 是两项对比的模型。

### 重新训练与评估

[MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) 使用 Keras 分发的版本。下载为 mnist.npz。脚本会校验 SHA-256。要从头跑语音，请另取 [Speech Commands v0.01](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz) 并保存为 commands.tar.gz，约 1.49 GB，SHA-256 为 743935421bb51cccdb6bdd152e04c5c70274e935c82119ad7faeec31780d811d。对应两套训练数据没有随包分发。

```sh
python match.py mnist.npz refit.npz
python compare.py mnist.npz refit.npz comparison
python verify.py mnist.npz
python train.py mnist.npz replay
python replay.py mnist.npz curve-replay.json
python speech/voice_data.py commands.tar.gz
python speech/audio.py speech.npz audio-results
```

重训受浮点实现和平台影响，离散选择可能分叉。match.py 为两项任务共享训练例程，内部 q7 指正交投影训练方法，语音实际使用 8 比特寄存器。web.py 从 mnist.npz 重建离线 HTML。

## 来源

- 创意参照 [Jiayi Weng](https://trinkle23897.github.io/beating-neural-nets/) 和 [Eugenio 的演示](https://x.com/ke_vgeniy/status/2137493021813768583)。这里的 500 字节计数与 Jelly 方案的目标和实现不同。
- [Miles Cranmer 的 MNIST 短程序](https://x.com/MilesCranmer/status/2137236204248764563) 及 [公开实现](https://github.com/mattn/go-neo-mnist)。MNIST 原始作者 Yann LeCun、Corinna Cortes、Christopher Burges。语音前端参考 LotusDecoder 的能量分位对齐。
- Pete Warden / Google [Speech Commands](https://arxiv.org/abs/1804.03209)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原始音频路径见 speech/clips/manifest.json。speech/clips 内为原始片段。
- 技术参考 [单比特分类器与多次数据编码](https://arxiv.org/abs/1907.02085)、[统一受控旋转](https://arxiv.org/abs/quant-ph/0407010)、[量子线路的 Householder 分解](https://arxiv.org/abs/2006.00016)。
