# 复核压缩实验

从仓库根目录开始。与[上一轮](../REPRODUCE.md)共用数据、评测协议和参考权重。以下命令按 Python 3.12、NumPy 2.3.5 测试。核验无需联网，不要加 `-O`。

```sh
python -m pip install -r requirements.txt
export C="$PWD/experiments/raw-six/compact"
export R="$PWD/runs/compact"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$R"
python "$C/verify.py"
python "$C/build.py" "$R"
cmp "$R/budgets.csv" "$C/budgets.csv"
cmp "$R/demo.html" "$C/demo.html"
```

[核验程序](verify.py) 从存档复算 11 份语音预测的命中数，另对 10 个原始 WAV 的两组模型独立计算全部类别的复振幅。重算 20,000 个目标字符、3,000 个选点和 1,000 条轨迹。使用 160 个四足、800 个手部存档时刻核对控制输出，用 48 帧的存档均方误差与 500 个原始色值探针核对视频。重新绑定 25 个静态 OpenQASM 2 示例。语音只导出一个窗口的一次回波，唐诗与周期世界分别给出一条确定路径的 12 和 8 个分支，两种控制器各取一个执行器。

如已有 Qiskit 2.2.3，可加 `--qiskit` 逐份独立核对门数和 P(1)。`--export` 会改写 [qasm/](qasm/)。[演示检查](check_demo.py) 另需 Playwright 和 Chromium，验证两种屏幕宽度、七个测项、计数切换和两段回放。

```sh
python "$C/verify.py" --qiskit
python "$C/check_demo.py"
```

## 重新搜索或直接评估

以下命令按模块独立运行，均在 **仓库副本** 中进行。搜索和评测会写入副本的 `compact/models`、`compact/results`。需要重建语音测试结果时，先准备[原数据与 PCM](../REPRODUCE.md#语音)。训练用缓存只用于提出和校准角度，测试从原始 PCM 重新计算。

```sh
# 在根目录运行，W 指向已有 pcm.npz 的目录
export W="$PWD/runs/raw-six"
mkdir -p "$W/weights"
python "$C/../speech.py" "$W"
python "$C/propose.py" "$W" "$W/weights"
python "$C/voice.py" lock "$W" "$W/weights"
python "$C/voice.py" test "$W"
```

用存档权重做完整语音评测时，准备好 `pcm.npz` 后只需最后一行。需要 g++ 14 与 OpenMP。重训请使用空的 weights 目录。候选略受浮点舍入和编译器影响。

```sh
python "$C/character.py"
python "$C/pick_short.py"
python "$C/phase.py"
python -c "import sys; sys.path.insert(0, sys.argv[1]); import pixels; pixels.vla()" "$C"
```

`phase.py` 在整数条纹族内求解、测试 1,000 条轨迹并核对全部起点和相对位移。视频需要 SciPy 1.17.0。补测脚本按顺序复用前一步的初值，只用偶数帧拟合。`pixels.py` 同时评测桌面和视频第一批候选。

```sh
python "$C/video_fit.py"
python "$C/pixels.py"
python "$C/symmetric.py"
python "$C/sweep_video.py"
python "$C/asymmetric.py"
python "$C/sidebands.py"
python "$C/boundary.py"
```

机器人使用 MuJoCo 3.3.7 和[原版场景](../../control/README.md)。`SCENES` 下应包含 `go2/scene.xml` 和 `hand/revo3_ball_scene.xml`。接触动力学跨平台有差异。

```sh
export SCENES="$PWD/runs/control"
python "$C/hands.py"
python "$C/bots.py"
python "$C/fingers.py"
python "$C/legs.py"
python "$C/replicate.py"
python "$C/rollout.py" --render
python "$C/build.py"
```

- `replicate.py` 只使用已存档的候选即可运行。用新的固定随机种子 91000 起比较两代控制器和 1,000 个未见布局，另重算四门视频全部误差与采样方差。生成视频真值需要 SciPy。`rollout.py` 去掉 `--render` 只生成轨迹，渲染另需 EGL、FFmpeg。
- `build.py` 从原版和本轮的 JSON 重新判断是否达标。CSV 的 `source` 对应 `results/<source>.json`，`total` 和 `max_gates` 分别为完整输出总门数和单条上限。`shortest` 按每项计。`sampled_accuracy` 仅在模拟过有限采样时填写。
- 所有主表行由已提交模型和评测数据生成。新搜索若选出不同线路，请用相应模型复核。演示文字和核验中的具体样例对应本次存档。
