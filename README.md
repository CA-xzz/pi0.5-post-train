# π0.5 Post-Train

本仓库提供 Piper 机械臂上的 π0.5 后训练代码。可以先用人工示范微调策略，再用基于 RLinf 的 RECAP 根据真机执行结果和人工纠正继续训练。部署支持 RTC 异步控制和 CUDA 推理加速。[RECAP 后训练](#recap-后训练)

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

默认以 25 Hz 同步记录观测和动作，相邻样本间隔 40 毫秒。Piper 控制循环为 50 Hz。已有 10 Hz 数据继续使用匹配的训练配置，新采集的 25 Hz 数据使用独立的数据目录。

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

## 训练时 RTC

π0.5 可以在微调时学习如何续接已确定的动作。单卡使用 [train_rtc.json](configs/train_rtc.json)，四卡使用 [train_ddp_rtc.json](configs/train_ddp_rtc.json)。部署时选择 `--rtc-mode trained`，每轮去噪固定已有动作前缀，省去推理引导的反向传播。原有 `--rtc` 仍启用 guided 模式。详见[训练与权重初始化](docs/training.md#训练时-rtc)和[离线检查](docs/inference.md#训练时-rtc)。

## RECAP 后训练

本项目使用 RLinf 的四个训练入口计算回报、拟合价值模型、标注优势和微调策略。价值模型由 SigLIP2、Gemma 3 和一个预测 201 档回报的网络组成。部署使用同一版本 RLinf 的 OpenPI CFG 采样器。Piper 负责真机采集、人工接管和动作下发。每条轨迹的任务取自采集时的 `--task`，同一轮可以训练多个任务。[RLinf 源码版本](https://github.com/RLinf/RLinf/tree/7a150695fb9a8b7750a316a408c0c9c7f76f8d47/examples/offline_rl) · [上游方法说明](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/recap.html)

### 采集策略轨迹

以下命令从仓库根目录运行。在终端输入本次任务指令，`ckpt` 指向本项目监督微调得到的检查点。使用键盘接管时执行：

```bash
read -r -p '任务指令：' task
ckpt=$(cat outputs/pi05_piper/last_checkpoint.txt)
data="$PWD/datasets/piper_joint_absolute"
run="$PWD/outputs/recap_round_1"

bash scripts/policy_python.sh -m piper_pi05.cli collect \
  --policy-checkpoint "$ckpt" --base-dir assets/pi05_base \
  --dataset-root "$data" --task "$task" --input keyboard --control-mode joint --batch-size 1
```

按 N 开始或结束录制，按 Tab 接管或交还控制。结束后按回车标记成功、F9 标记失败、退格丢弃。手柄接管使用 `--input gamepad --control-mode eef`。采集器记录实际发送的动作、每条轨迹的结果和接管区间，支持在同一数据目录追加不同任务。[设备与按键设置](docs/collection.md)

### 准备 RLinf 环境与数据

在 Linux GPU 机器上单独安装 RLinf。下列命令中的 `libero` 选择上游 OpenPI 依赖和双相机输入格式。训练读取 Piper 的任务、关节角和夹爪开度，固定相机和腕部相机分别对应 `image` 和 `wrist_image`。

```bash
export RLINF_ROOT="$PWD/../RLinf"
git clone https://github.com/RLinf/RLinf.git "$RLINF_ROOT"
git -C "$RLINF_ROOT" checkout --detach 7a150695fb9a8b7750a316a408c0c9c7f76f8d47
(cd "$RLINF_ROOT" && bash requirements/install.sh embodied --model openpi --env libero)
rlpy="$RLINF_ROOT/.venv/bin/python"
uv pip install --python "$rlpy" 'datasets==3.6.0' 'pyarrow==20.0.0'
uv pip install --python "$rlpy" --no-deps 'lerobot==0.3.3'

siglip="$PWD/assets/siglip2-so400m-patch14-224"
gemma="$PWD/assets/gemma-3-270m"
.venv-train/bin/hf download google/siglip2-so400m-patch14-224 --local-dir "$siglip"
.venv-train/bin/hf download google/gemma-3-270m --local-dir "$gemma"
export OPENPI_DATA_HOME="$PWD/assets/openpi_cache"
mkdir -p "$OPENPI_DATA_HOME/big_vision"
cp assets/pi05_base/paligemma_tokenizer.model "$OPENPI_DATA_HOME/big_vision/"
```

用 Piper 训练环境把 LeRobot v3 数据导出到新一轮目录。导出器为 RLinf 的 LeRobot v2.1 读取器生成逐轨迹 Parquet，保留双相机、实际动作、任务、成功结果和逐帧接管标记。人工示范与策略轨迹分别进入 SFT 和 rollout 数据集。动作和状态的归一化统计只取训练轨迹。

```bash
.venv-train/bin/python -m pi05_train.configure_recap \
  --dataset-root "$data" --run-dir "$run" --split-from "$ckpt/data_manifest.json"
.venv-train/bin/python -m pi05_train.rlinf_checkpoint \
  --weights "$ckpt" --base-dir assets/pi05_base --run-dir "$run" --output "$run/initial_policy"
```

`--split-from` 适用于沿用原轨迹编号的累积数据集。在独立数据集上，可用 `--validation-episodes 1 4` 指定要保留的轨迹编号，省略划分参数则全部用于训练。已确认全部成功的旧示范可用 `--successful-demos`。外部结果文件可用 `--annotations`，其中 `dataset_sha256` 对应原数据集摘要，`episodes` 为含 `episode_index`、`success` 和左闭右开 `interventions` 区间的记录。检查点转换会把语言模型 LoRA 合并到基础权重，保留完整动作专家，供 RLinf 微调。

### 五折交叉拟合、优势标注与 CFG 训练

每轮先计算回报，再用五折交叉拟合（cross-fitting）生成策略训练标签。分折单位是整条训练轨迹。程序按示范或策略采集、成功或失败、是否发生接管分层，再打乱各层的轨迹并均匀分配。外部验证轨迹保留在原验证集中。

```bash
"$rlpy" -m pi05_train.rlinf_recap returns --run-dir "$run"

"$rlpy" -m pi05_train.crossfit_recap --run-dir "$run" \
  --siglip "$siglip" --gemma "$gemma" --folds 5 --seed 42 --steps 3000

"$rlpy" -m pi05_train.rlinf_recap cfg --run-dir "$run" \
  --policy-checkpoint "$run/initial_policy" \
  --override runner.max_steps=3000 --override runner.save_interval=3000
```

每个价值模型从相同的预训练骨干独立开始，用四折训练，只给剩余一折打分。单模型和五折交叉拟合都默认用 25 步计算优势，在 25 Hz 下对应 1 秒。同一轨迹的当前观测和后续观测由同一个模型估值。各折共用由奖励规则、折扣和最长训练轨迹推得的回报范围。程序按原始轨迹和帧编号合并连续优势，再用全部折外训练帧的第 70 百分位数统一打标。示范帧沿用 RLinf 的正标签，策略轨迹及其接管帧使用统一阈值。

默认每步奖励为 −1，成功终止为 0，失败终止为 −300。CFG 默认仅对正样本加入优势条件，正样本有 10% 的概率省略条件。训练和推理沿用上游 `pi05_libero` 配置，任务提示来自数据，`discrete_state_input=False` 表示提示中不加入离散化的关节状态。

`--steps` 指每折的训练步数。五折需要至少五条训练轨迹，样本较少时可设 `--folds 2`。可用 `--value-override actor.micro_batch_size=4` 调整每卡训练批量，用 `--score-override advantage.batch_size=16` 调整标注批量，用 `--nproc 4` 启用四卡标注。各折顺序运行，使用 RLinf 的 Ray/FSDP 训练。分折数据额外占用约一份训练集的磁盘空间，各折分别保存检查点。中断后重新执行相同命令会复用已完成的阶段。已有 N=10 的轮次如需改用 N=25，请在新的轮次目录重新生成优势标签。

分折名单在 `$run/crossfit/plan.json`。每个训练数据集的 `meta/advantages_piper_oof.parquet` 保留原始 Piper 帧号 `source_index`、折号 `fold`、当前和后续价值、连续优势及最终标签。`$run/crossfit/complete.json` 记录全局阈值和总帧数。CFG 会读取已完成的折外标签。已有的单价值模型实验仍可使用 `rlinf_recap value` 与 `rlinf_recap advantages`，在独立轮次目录中生成和使用 `advantages_piper.parquet`。

### CFG 推理与下一轮采集

导出策略时一起保存训练配置和 Piper 归一化统计。在 GPU 机器上启动服务。推理时上游采样器在每一步去噪中按 `v_uncond + scale × (v_cond − v_uncond)` 合成速度预测，`--guidance-scale` 可以调节引导强度，默认沿用训练配置。

```bash
.venv-train/bin/python -m pi05_train.rlinf_checkpoint \
  --weights "$run/cfg/checkpoints/global_step_3000" --run-dir "$run" --output "$run/policy"
"$rlpy" -m pi05_train.rlinf_serve --checkpoint "$run/policy" --guidance-scale 1.0
```

在另一个终端运行以下命令。若模型和机械臂位于两台机器，可将 GPU 机器的 8810 端口通过 SSH 转发到机械臂主机。两路相机图像、7 维状态和当前指令送入服务，返回 25 Hz 的绝对关节和夹爪动作。默认先预览，加 `--execute` 并在窗口按 E 后执行。

```bash
read -r -p '任务指令：' task
server=http://127.0.0.1:8810
bash run_policy.sh --policy-server "$server" --task "$task"

# 用同一策略采集下一轮数据，Tab 仍可切换人工控制
.venv/bin/python -m piper_pi05.cli collect --policy-server "$server" \
  --dataset-root datasets/piper_joint_absolute --task "$task" \
  --input keyboard --control-mode joint --batch-size 1
```

下一轮使用新的 `--run-dir` 导出累积数据，再用 `rlinf_checkpoint --weights` 指定上一轮的 `policy` 目录，生成本轮的 `initial_policy`。RLinf 模式使用原生 CFG 采样。下文的 RTC 和 CUDA Graph 参数用于本地 LeRobot 检查点。

## 推理与 RTC

`--checkpoint` 接受本项目训练器生成的任意完整检查点目录。下面以第 500 步为例，路径可替换为任意训练步的检查点。

```bash
# 本地观测预览与策略推理
bash run_policy.sh \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --task "Open the drawer" --base-dir assets/pi05_base --rtc

# RTC + CUDA Graph + 计算简化；加 --execute 后，在窗口按 E 使能
bash run_policy.sh \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --task "Open the drawer" --base-dir assets/pi05_base --rtc \
  --rtc-refiner-steps 49 --rtc-blend-steps 20 \
  --backend cuda-graph-simplified --execute
```

推理使用 [config/keyboard.yaml](config/keyboard.yaml) 中的设备配置，`--task` 设置任务指令，`--start-pose` 指定本机起始姿态。策略动作间隔默认是 40 毫秒（25 Hz）。Piper 每 20 毫秒（50 Hz）读取反馈，按当前策略目标和运动限制下发指令。使用旧的 10 Hz 检查点时，将部署配置的 `fps` 设为 10。

本地 LeRobot 策略每次预测 50 步。开启 RTC 后，默认在剩余 49 步时就可以请求下一段动作。已有请求在计算时，Piper 继续执行当前动作段，新结果返回后跳过已过去的步。常规部署和 RLinf 采集每次执行前 5 步（0.2 秒）后再请求模型。RLinf CFG 服务默认每次预测 10 步。

离线检查、后端对比与性能测量命令见[推理与加速说明](docs/inference.md)。

## 代码结构

```text
piper_pi05/    人工示范与策略执行采集、人工接管、机器人接口、RTC、推理与加速
pi05_train/    数据处理、π0.5 微调、RLinf 数据转换、价值训练、优势标注与 CFG 策略训练
config/       机械臂、相机与手柄配置
configs/      训练配置
scripts/      安装、下载、训练、推理检查与加速测量
tests/        采集、数据处理、控制和加速实现的测试
docs/         采集、训练与部署说明
```

## 许可证

代码采用 [Apache-2.0](LICENSE)。Xbox 映射改编自 Gamepad_PiPER，Piper 运动学模型来自 piper_ros，相关许可和来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型遵循各自上游许可。贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。
