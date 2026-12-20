# 推理、RTC 与加速

## 准备

```bash
bash scripts/setup_inference.sh
```

推理使用本项目训练器生成的混合检查点和基础模型。`--checkpoint` 为必填目录，支持任意训练步和目录名称；`--base-dir` 默认指向 `assets/pi05_base`。本机运动起点由采集环境的 `save-start` 命令生成。

将 `config/keyboard.yaml` 的 CAN、相机、夹爪行程和控制边界设置为实际设备参数，并与采集配置保持一致。当前执行器使用双相机、7 维绝对动作、25 Hz 和 50 步动作段。

## 本地部署

采集和推理时使用相同的任务指令。

```bash
read -r -p '任务指令：' task
bash run_policy.sh \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --base-dir assets/pi05_base \
  --config config/keyboard.yaml \
  --task "$task" \
  --rtc --rtc-refiner-steps 49 --rtc-blend-steps 20 \
  --backend cuda-graph-simplified
```

该命令打开设备预览并计算动作。添加 `--execute` 后可在窗口按 E 使能；空格停止，Esc 退出。使能前检查当前关节与本机起始姿态。`--start-pose` 指定姿态文件，`--seconds` 设置会话时长。`--headless` 仅用于预览。

## RTC

`rtc_control.py` 按采集数据的 25 Hz 时间轴管理动作。后台线程生成新动作段，主线程下发当前动作；新结果返回时跳过推理期间已过期的部分。

- `--rtc-refiner-steps`：旧动作段剩余步数达到该值时请求新动作，范围 1 到 49。
- `--rtc-blend-steps`：新动作段开头参与旧动作前缀引导的步数，范围 1 到 50。
- 推理延迟由执行器估算，传给 LeRobot RTC 的前缀引导计算。

默认阈值为 49，前缀引导为 20 步。关闭 `--rtc` 使用普通动作段执行。上游 RTC 算法由固定版本的 LeRobot 提供，仓库包含动作时间轴、异步调度和 CUDA Graph 的前缀缓冲实现。

## 训练时 RTC

`--rtc-mode off` 为默认模式。`--rtc` 等价于 `--rtc-mode guided`，可使用原有检查点。`--rtc-mode trained` 要求检查点记录正数 `rtc_training_max_delay`。第一段从噪声生成，后续每次去噪都固定上一段尚未执行的前 d 步，只生成其余动作。d 随实测延迟更新，上限为训练配置值。`--rtc-blend-steps` 只用于 guided 模式。重规划阈值 `--rtc-refiner-steps` 应至少覆盖最大训练延迟。若结果到达时已过去的步数超过训练范围，控制程序会停止并保留原有超时检查。

单卡示例使用下列命令。四卡训练结果位于 `outputs/pi05_piper_ddp_rtc/checkpoints/`。

```bash
ckpt=outputs/pi05_piper_rtc/checkpoints/step_001000
# 离线检查
bash scripts/policy_python.sh scripts/check_rtc.py \
  --checkpoint "$ckpt" --rtc-mode trained --delay 4 --backend eager \
  --dataset-root datasets/piper_joint_absolute

# 设备预览
read -r -p '任务指令：' task
bash run_policy.sh --checkpoint "$ckpt" --task "$task" --rtc-mode trained
```

离线检查会核对前缀是否逐步保持一致，并比较相同噪声下后续动作的变化。可分别测试延迟 0、4 和训练上限。下文的性能测量和图重放检查也可加 `--rtc-mode trained`，使用同一新检查点并为其创建独立的输入文件和报告。简化后端会额外缓存干净动作对应的时间条件。

## 离线检查

```bash
bash scripts/policy_python.sh scripts/check_policy.py \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --dataset-root datasets/piper_joint_absolute

bash scripts/policy_python.sh scripts/check_rtc.py \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --dataset-root datasets/piper_joint_absolute --rtc-blend-steps 20
```

这些入口读取检查点中记录的验证轨迹，不连接机械臂。数据需与检查点的数据索引对应，RTC 检查需要至少一条超过 5 帧的验证轨迹。结果保存在本地 `reports/inference/offline/`。

基础模型测速脚本 `scripts/benchmark_pi05.py` 使用合成图像，通过 `--prompt` 指定任务指令。微调模型的离线检查和 RTC 性能测量直接读取验证集中的任务指令。

## 加速测量

先用 Eager 生成输入文件，再让三个后端读取相同观测、前缀和随机种子：

```bash
bash scripts/policy_python.sh scripts/benchmark_rtc_acceleration.py \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --dataset-root datasets/piper_joint_absolute \
  --backend eager --bundle reports/acceleration/inputs.pt \
  --output reports/acceleration/eager.json --profile

bash scripts/policy_python.sh scripts/benchmark_rtc_acceleration.py \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --backend cuda-graph --bundle reports/acceleration/inputs.pt \
  --output reports/acceleration/graph.json \
  --compare reports/acceleration/eager.json --profile

bash scripts/policy_python.sh scripts/benchmark_rtc_acceleration.py \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --backend cuda-graph-simplified --bundle reports/acceleration/inputs.pt \
  --output reports/acceleration/simplified.json \
  --compare reports/acceleration/eager.json --profile
```

默认预热 5 次、测量 30 次，测量用前缀引导为 10 步，可通过参数更改。完整推理计时包含预处理、传输、视觉编码、语言预填充、动作生成与后处理；CUDA events 单独测量动作去噪与 RTC 阶段。图捕获时间单独记录，输入文件通过检查点参数哈希绑定模型。

`cuda_graph.py` 捕获固定形状的动作计算，重放时更新输入和 RTC 缓冲。`graph_simplify.py` 折叠静态 RMSNorm 缩放、合并 QKV 和 MLP 投影、预计算时间条件；LoRA 分支保持独立。`rope_fused.py` 使用 Triton 融合 RoPE。变换作用于内存中的推理模型，磁盘检查点保持原样。

完整模型图重放检查与单元测试：

```bash
bash scripts/policy_python.sh scripts/check_cuda_graph.py \
  --checkpoint outputs/pi05_piper/checkpoints/step_000500 \
  --bundle reports/acceleration/inputs.pt --output reports/acceleration/equivalence.json

SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  bash scripts/policy_python.sh -m pytest -q
```

完整测试需要 IK 接口与 CUDA。模型级测量需要自行准备权重和验证数据；单元测试使用合成输入。
