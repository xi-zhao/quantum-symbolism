# 复核六项实验

本目录的脚本采用 Python 3.12、NumPy 2.3.5。下列命令从仓库根目录开始。全程使用本地工作目录，复核不改动存档。不要加 `-O`，部分检查使用 Python 断言。

## 先做离线核验

```sh
python -m pip install -r requirements.txt
export X="$PWD/experiments/raw-six"
export R="$PWD/runs/raw-six"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$R/models" "$R/results"
python "$X/check.py"
python "$X/text.py" 明月
```

[核验脚本](check.py) 使用已提交的权重和测试材料。它不会访问网络或训练模型。

- 语音核对 2,567 条的存档结果。另从十个原始 WAV 逐采样点执行所有类别，用批量 2 × 2 复矩阵乘积独立核对单比特脉冲模拟。双精度误差最大约 4.85 × 10⁻¹¹。
- 重算全部唐诗目标字符及四组消融、全部桌面分数和世界轨迹。抽检真实编码、动作、逆编码三段连缀的复振幅。
- 对存档的无扰动仿真轨迹重算 1,920 个 Go2 力矩与 42,000 个 Revo3 位置命令。检查 500 个视频色值和 48 帧存档误差。
- 重新绑定 18 个 [OpenQASM 2](qasm/) 示例。样例包括唐诗「明月」之后预测「照」所经过的 12 个分支。语音 QASM 只导出一个回波。完整语音按 [gates.py](gates.py) 的循环定义执行。

如已有 Qiskit 2.2.3，可以运行 `python "$X/check.py" --qiskit`。本次的 [核验记录](results/audit.log) 包括这些导出文件的逐项比对。QASM 是给定输入的静态样例，模型参数位于 [models/](models/)。

## 重训与独立评测

```sh
python "$X/reach.py" "$R/models"
python "$X/world.py" "$R/models"
python "$X/text.py" fit "$R/models"
python "$X/report.py" "$R/results" "$R" vla jepa language
```

前三行重训并把候选模型写入 `$R/models`。默认评测读取已提交的模型，确保归档比较可重复。要评估重训权重，可在相应评测命令前加 `RAW6_MODELS="$R/models"`。不要混用不同配置下的特征缓存。独立检查保留读取归档模型与结果。

### 语音

另取 [Google Speech Commands v0.01](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz)，以 `commands.tar.gz` 放在 `$R` 下。原始包约 1.49 GB，程序校验 SHA-256。需要 g++ 与 OpenMP，已在 Linux、g++ 14、16 GB 内存上测试。预留约 8 GB 磁盘给原始包、原始 PCM 和训练用中间门缓存。只复核冻结模型时可跳过中间两行。

```sh
python "$X/pcm.py" "$R/commands.tar.gz" "$R/pcm.npz"
python "$X/speech.py" "$R"
python "$X/speech_fit.py" "$R"
python "$X/report.py" "$R/results" "$R" voice
```

训练用单精度缓存生成有限角度提案，完整回波使用验证集挑选并校准。训练输出为 `$R/voice.npz`，重训评估当前任务时指定 `RAW6_MODELS="$R"`。测试用双精度重新执行原始波形。核对过单、双精度的 2,567 个预测，标签完全一致，最大概率偏差约 2.43 × 10⁻⁶。优化器的离散路径可能随编译器、向量指令及浮点舍入发生变化。

### 视频

生成用作输入和参考的原创场景还需 SciPy 1.17。第二行在生成奇数帧真值之前会完成所有预测，并保存演示用的原始 RGB 帧。

```sh
python "$X/movie.py" "$R/models"
python "$X/report.py" "$R/results" "$R" video
```

### MuJoCo 控制

按 [控制实验的场景说明](../control/README.md) 取相同的两个固定版本。`SCENES` 指向同时包含 `go2/scene.xml` 和 `hand/revo3_ball_scene.xml` 的目录。需要 MuJoCo 3.3.7。只复测存档参数时可以省略两个 `robot.py` 命令。末尾数字为进程数。

```sh
export SCENES="$PWD/runs/control"
python "$X/robot.py" go2 "$R/models" 2
python "$X/robot.py" revo3 "$R/models" 2
python "$X/control_eval.py" "$R/results" 2
```

动力学接触对平台敏感。控制评测的 `values` 每行按种子排列。Go2 记录完成步数、最后的 x/y/z、姿态四元数末分量绝对值的最大值。Revo3 记录完成步数、累计角路程除以 2π、角速度向量积分除以 2π 的三个分量和最低球心高度。存档轨迹每五个控制步保留一行时间、位置、速度和控制命令。

### 重新生成离线演示

[demo.html](demo.html) 可直接下载打开。要重建，需要先完成视频评测和场景准备，并使本机 FFmpeg、EGL 与 MuJoCo 可用。渲染读取已提交的两份仿真轨迹。脚本默认把 HTML 写入工作目录 `$R`，不会覆盖提交的文件。最后一行只在已安装 Playwright、Chromium 时使用。

```sh
python "$X/render.py" "$R"
python "$X/build_demo.py" "$R"
python "$X/check_demo.py"
```

## 与已有工作的关系

复用 [早期 MNIST](../short-qubit/) 中的单输入旋转及有限候选搜索思路。复用 [原版各项实验](../../README.md) 的数据划分、场景、生成器和评测基准。语音不调用旧特征前端，唐诗只复用词表与文本，VLA 和世界预测只复用场景定义，机器人不载入旧控制器，视频只复用光结渲染器。

方法背景包括 [单比特数据重上传](https://arxiv.org/abs/1907.02085)、[量子信号处理](https://arxiv.org/abs/1606.02685) 和 [数据编码与频谱表达](https://arxiv.org/abs/2008.08605)。世界实验借用了联合嵌入预测的任务形式。具体的脉冲网格、损失和门布局是本次小规模实验设计。
