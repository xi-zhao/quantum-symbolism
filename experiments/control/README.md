# 一个比特能写出怎样的控制律？

| Go2 四足机器人 | Revo3 灵巧手 |
|---|---|
| ![Go2 仿真截图](go2.jpg) | ![Revo3 仿真截图](hand.jpg) |

## Go2

[策略](dog.py) 为 12 个关节分别设置 `Ry(θ)`，通过 ⟨Z⟩ 得到余弦信号。角度来自时间、腿的相位、姿态及角速度。传感器反馈、目标关节角缩放和 PD 控制均为经典计算。12 个角对应独立的单比特设置。[训练](gait.py) 直接搜索 12 个控制参数。

在 20 个固定扰动种子下各跑 8 秒，记录是否到达 800 个控制步。机身过低或倾斜过大即提前终止。[结果](robot_eval.json) 同时报告实际距离，避免把站着不动算成有效行走。

| 策略 | 跑满 8 秒 | 平均前进 |
|---|---:|---:|
| 训练后 | 20 / 20 | 21.10 m |
| 去反馈 | 3 / 20 | 3.48 m |
| 初始参数 | 20 / 20 | 0.30 m |

## Revo3

[单比特公式](hand_quant.py) 对 `Ry(8t)|0⟩` 读出 ⟨X⟩ 和 ⟨Z⟩，分别是 `sin(8t)` 和 `cos(8t)`。它复用 Lixin Xu 的控制器种子。两个期望值在真机上需要分开测量。模拟 10,000 个时刻，和原始三角控制律相比的最大绝对输出误差为 [4.44 × 10⁻¹⁶](hand_eval.json)。该等价性来自二倍角公式。

## 重跑 MuJoCo

`python verify.py` 在仓库根目录就能核对解析式。要复现物理仿真，需要 MuJoCo 3.3.7 和两个上游场景。网格未随本仓库重复分发。从仓库根目录启动，用单独的工作目录保存结果。

```sh
root="$PWD/experiments/control"
mkdir -p runs/control
cd runs/control
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git models
git -C models sparse-checkout set unitree_go2
git -C models checkout --detach 0b8773ab17a2472e819ac366cd9f73d4df352435
ln -s models/unitree_go2 go2
git clone --no-checkout https://github.com/DavidLXu/revo3-heuristic-learning.git hand
git -C hand checkout --detach 02a6f6889383f280f6ab8ff1b3fbbaef496f2983
cp "$root/gait.npy" .
python "$root/dog_eval.py"
python "$root/hand_quant.py"
```

两项均为仿真实验。可选 `--render` 导出 Go2 无扰动轨迹，需要 FFmpeg 和可用的 OpenGL 后端。[上游许可](../../NOTICE.md)
