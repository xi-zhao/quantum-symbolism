# Quantum Symbolism · 量子符号主义

[English](README.en.md) · [离线演示](experiments/short-qubit/demo.html) · [实际门表](experiments/short-qubit/results/qasm/scan110/c7.qasm) · [134 组结果](experiments/short-qubit/results/scores.csv) · [复现实验](docs/reproduce.md)

> **[六项单比特新实验](experiments/raw-six/)**　从原始语音、字符、RGB 和传感器直接驱动量子门，全程不用梯度下降。[离线交互](experiments/raw-six/demo.html) · [核验命令](experiments/raw-six/REPRODUCE.md)

> **[门数压缩实验](experiments/raw-six/compact/)**　VLA 每个位置 4 门，周期世界每条路径 592 门。[51 个实测候选](experiments/raw-six/compact/budgets.csv) · [压缩版回放](experiments/raw-six/compact/demo.html)

**1 个量子比特，直接读手写数字的原始像素。每类最多 110 个旋转门，能过 95% 吗？**

在 MNIST 官方测试集上，答对了 **9,501 / 10,000**。只多对一张。

同一个比特重置后跑十套不同的门，合计 **1,097 门**，读取 502 个不同像素。用理想概率选出得分最高的数字。换成每类采样 1,000 次，平均准确率降到 **94.83%**。这就是这个实验最有意思的地方。

[![选择门数，查看线路读了哪些像素，逐门跟踪数字 7 的概率](experiments/short-qubit/preview.png)](experiments/short-qubit/demo.html)

下载 [demo.html](experiments/short-qubit/demo.html)，在本地浏览器打开即可。拖动门数，点「错题」，逐门查看角度和像素，也可以导出 OpenQASM。网页内含全部一万张测试图，离线运行。

## 从 16,848 门到 110 门

每个输入门只看一个灰度值。轴、位置和两个系数在推理前固定。十个类别独立执行同一流程。

```text
              θₖ = wₖ · pixel[iₖ] / 255 + bₖ
                     │
|0⟩ ── Ry(θ₁) ── Ry(θ₂) ── ··· ── Rx(θ₁₁₀) ── P(1)
                  示例为数字 7 的线路
```

| 约束 | 单类最多旋转门 | 十类合计 | 覆盖像素 | 理想准确率 | 每类 1,000 次采样 |
|---|---:|---:|---:|---:|---:|
| [最短达标候选](experiments/short-qubit/results/scan110.json) | **110** | 1,097 | 502 | **95.01%** | 94.83% |
| [稍留余量](experiments/short-qubit/results/scan122.json) | 122 | 1,218 | 521 | 95.29% | 95.12% |
| [只用标签，无教师](experiments/short-qubit/results/scan400.json) | 400 | 3,979 | 656 | 95.68% | 95.59% |
| [保留像素对交换子](experiments/short-qubit/results/pair97.json) | 580 | 5,800 | 435 | 95.14% | 95.03% |
| [每类读完全部像素](experiments/short-qubit/results/scan784.json) | 784 | 7,840 | 784 | 95.58% | 95.57% |

按静态化简后的逻辑旋转门计数，制备、复位、测量和重复采样另计。有限采样结果取 40 次模拟的平均值，未加器件噪声。

- **如何训练**　离散搜索直接比较候选损失，不求梯度。110 门版训练时还使用了较长的 [98.10% 单比特教师线路](experiments/pixel-flips/) 的输出。推理只需短线路。[训练日志与筛选过程](experiments/short-qubit/)
- **如何理解最短**　先评测 97 个冻结模型，再补测 37 个。110 门是这轮搜索中跨线的最短预算。测试集被反复用于比较长度，没有独立外部复验，也没有全局最小性证明。
- **物理边界**　全部结果来自经典模拟。单比特演化只需更新三维布洛赫向量。这里研究门序列能表达什么，尚无量子加速或硬件优势证据。

## 现在就跑

使用 Python 3.12，在仓库根目录执行。安装好 NumPy 后，核验与续写都可离线运行。

```sh
python -m pip install -r requirements.txt
python verify.py
python experiments/language/sample.py 明月
```

核验会从权重重算上表中的 110、580、784 门三条线路，对比每张图的预测，检查另外 131 个候选的存档分数，并运行下面各方向的核心检查。[逐项复现及可选依赖](docs/reproduce.md)

## 同一问题，换一种任务

这里把用明确的门、参数和测量写出可检验算法的做法称为「量子符号主义」。每项实验同时交代经典计算做了什么、量子线路做了什么，以及一个简单的对照能做到多少。

| 方向 | 可运行的实验 | 关键对照或限制 |
|---|---|---|
| [原始像素 · 无梯度搜索](experiments/pixel-flips/) | 4,923 字节的二值权重推理程序达到 97.04%，多档角度加平移训练达到 98.10% | 每类 16,848 个旋转门，字节数和门数分开计 |
| [原始像素 · Adam 对照](experiments/raw-qubit/) | 单比特像素对线路 98.42% | 近似参数量的单隐层 ReLU 为 97.62% |
| [语音与图像 · 相同前端](experiments/projections/) | 8 比特辨别十个口令，2,190 / 2,567。另有 [500 字节数字分类器](experiments/projections/mnist500.py) | 语音 ReLU 答对 2,174 条，双方都用经典声学特征和 Adam |
| [语言 · 唐诗续写](experiments/language/) | 12 比特，4,096 字，下一字困惑度 581.34 | 单字频率基线 1,315.05。受控旋转实现平滑三元模型 |
| [VLA · 按颜色选抓取点](experiments/vla/) | 1,000 张合成桌面，三条指令，3,000 / 3,000 | 直接找 RGB 通道峰值也全对，未执行物理抓取 |
| [JEPA · 预测 12 步后的表征](experiments/jepa/) | 16 × 16 环面，1,000 / 1,000 次终点命中 | 所有单步转移已见，保持初始状态命中 56 次 |
| [具身 · 四足与灵巧手](experiments/control/) | Go2 在 MuJoCo 中 20 次均走满 8 秒，平均前进 21.10 米 | 去掉反馈后仅 3 次走满。单比特输出有解析等价式 |
| [视频 · 补回没见过的帧](experiments/video/) | 从偶数帧拟合周期光结，奇数帧 PSNR 28.54 dB | 线性插值 28.66 dB，任务限于单段视频重建 |

[数据与许可](NOTICE.md) · [方法来源与复现实验](docs/reproduce.md)
