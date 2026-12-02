# π0.5 Post-Train

在 Piper 机械臂上完成 π0.5 真机后训练与本地部署。仓库提供 Xbox 手柄采集、LeRobot 数据处理、分模块微调、RTC 异步控制和 CUDA 推理加速代码。

[项目展示页](https://ca-xzz.github.io/embodied-ai-research/pi0.5-post-train/)

## 方法

- **真机采集**：使用 Xbox 兼容手柄控制末端位姿，经 IK 转换为关节目标，同步记录固定相机、腕部相机、机器人状态、绝对关节动作和语言指令。
- **数据处理**：按物理范围过滤异常帧，排除包含异常帧的动作窗口，基于全部有效训练帧重新计算各维 State / Action 的 q01 / q99。
- **分模块微调**：冻结视觉编码器，对语言 Transformer 使用 LoRA，全量更新动作专家与动作、时间映射层，支持单卡和 DDP 训练。
- **RTC 控制**：异步生成动作段，根据执行时间接续动作，通过旧动作前缀引导新动作段；重规划阈值和前缀引导步数均可配置。
- **推理加速**：提供 Eager、CUDA Graph 和 CUDA Graph 加计算简化三种后端，包含 RMSNorm 缩放折叠、QKV 合并、时间条件预计算和 Triton RoPE 融合。

输入为两路 RGB、7 维状态和语言指令，输出为 6 个关节的绝对角度与归一化夹爪开度。动作使用弧度，夹爪 0 为闭合、1 为张开。数据、权重、标定文件和实验产物由使用者在本地准备。

## 安装

环境为 Linux、Python 3.10 和 LeRobot 0.4.4。采集使用 Piper SDK 0.6.1、Pygame、TRAC-IK 与 ROS 2 Humble 库；训练使用 PyTorch 2.7.1 / CUDA 12.6；加速推理使用 PyTorch 2.10 / CUDA 13.0。三个环境分别安装，依赖见 [requirements](requirements)。

```bash
git clone https://github.com/CA-xzz/pi0.5-post-train.git
cd pi0.5-post-train

# 安装 uv 后，按需创建环境
bash scripts/install.sh          # 采集环境 .venv，构建 IK 接口
bash scripts/setup_training.sh   # 训练环境 .venv-train
bash scripts/setup_inference.sh  # 推理环境 .venv-inference
```

采集前配置 CAN、相机和夹爪行程，并准备 TRAC-IK 库，步骤见[采集说明](docs/collection.md)。Transformers 固定到包含 π0.5 修改的提交，安装脚本使用对应源码包。

## 数据采集与处理

```bash
# 测试手柄输入
.venv/bin/python -m piper_pi05.cli gamepad-test

# 保存当前机械臂姿态，作为本机回位目标
.venv/bin/python -m piper_pi05.cli save-start

# Xbox 采集；A 开始或结束，X 确认成功，Start 提交当前批次
.venv/bin/python -m piper_pi05.cli collect --input gamepad \
  --task "Pick up the object and place it in the box" \
  --dataset-root datasets/piper_joint_absolute

# 校验、回放与训练数据检查
.venv/bin/python -m piper_pi05.cli validate --dataset-root datasets/piper_joint_absolute
.venv/bin/python -m piper_pi05.cli replay --dataset-root datasets/piper_joint_absolute --episode 0
.venv-train/bin/python scripts/inspect_data.py \
  --config configs/train.json --output reports/data_manifest.json
```

采集默认在启动和结束录制时回位，并闭合夹爪。首次配置时可用 `--no-startup-return` 跳过启动回位。按 B、空格或切出窗口会停止运动。完整按键、批量保存和恢复方式见[采集说明](docs/collection.md)。

## 训练

修改 [configs/train.json](configs/train.json) 中的数据目录和训练参数。轨迹数、帧数从数据集读取；`validation_fraction` 设置验证集比例，`split: all` 使用全部轨迹训练。

```bash
# 下载基础模型与 tokenizer
.venv-train/bin/python scripts/fetch_assets.py --config configs/train.json

# 单卡训练
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh --config configs/train.json --execute

# 四卡 DDP
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_ddp.sh \
  --config configs/train_ddp.json --execute
```

去掉 `--execute` 可查看配置。训练步数、保存间隔和数据划分均由配置控制；恢复训练使用 `--resume 检查点目录`。数据过滤、归一化、DDP 与检查点格式见[训练说明](docs/training.md)。

## 推理与 RTC

`--checkpoint` 接受本项目训练器生成的任意完整检查点目录。下面以第 500 步为例，路径可替换为任意训练步的检查点。

```bash
# 本地观测预览与策略推理
bash run_orange.sh \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --base-dir assets/pi05_base --rtc

# RTC + CUDA Graph + 计算简化；加 --execute 后，在窗口按 E 使能
bash run_orange.sh \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --base-dir assets/pi05_base --rtc \
  --rtc-refiner-steps 49 --rtc-blend-steps 20 \
  --backend cuda-graph-simplified --execute
```

推理使用 [config/orange_policy.yaml](config/orange_policy.yaml) 中的设备配置，`--task` 设置任务指令，`--start-pose` 指定本机起始姿态。当前真机执行器使用 10 Hz、50 步动作段和双相机 7 维动作接口。

离线检查、后端对比与性能测量命令见[推理与加速说明](docs/inference.md)。

## 代码结构

```text
piper_pi05/    Xbox 与键盘采集、机器人接口、数据写入、RTC、推理与加速
pi05_train/    数据过滤、全局统计、模型加载、单卡与 DDP 训练
config/       机械臂、相机与手柄配置
configs/      训练配置
scripts/      安装、下载、训练、推理检查与加速测量
tests/        采集、数据处理、控制和加速实现的测试
docs/         采集、训练与部署说明
```

## 许可证

代码采用 [Apache-2.0](LICENSE)。Xbox 映射改编自 Gamepad_PiPER，Piper 运动学模型来自 piper_ros，相关许可和来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型遵循各自上游许可。贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。
