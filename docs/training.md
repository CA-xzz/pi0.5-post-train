# 数据处理与 π0.5 训练

## 配置数据

单卡配置为 `configs/train.json`，DDP 配置为 `configs/train_ddp.json`。两者均读取 `dataset.root` 指定的 LeRobot v3 数据，目录相对于仓库根目录解析，也可使用绝对路径。

轨迹数与帧数读取 `meta/info.json`，不限制数据集规模。轨迹编号须从 0 连续排列，采样频率为 25 FPS。数据需包含双相机、7 维状态与动作，以及采集器生成的 `meta/piper.json`。

`dataset.split: holdout` 使用独立验证集；`validation_fraction` 指定验证比例，验证轨迹数为轨迹总数乘比例后取整，至少保留一条训练轨迹和一条验证轨迹。轨迹按采集顺序分段，在每段中根据 `seed` 选择验证轨迹。`split: all` 使用全部轨迹训练。单条轨迹可使用 `all`。

## 训练时 RTC

训练时 RTC 采用 [Training-Time Action Conditioning](https://arxiv.org/abs/2512.05964)。训练器为每个样本独立抽取延迟步数 d，保留前 d 步示范动作，将这些位置的去噪时间设为 0。只对后续有效动作的 7 个维度计算损失。轨迹末尾会缩短前缀，至少保留一个有效预测目标。未设置 `model.rtc_training_max_delay` 或设为 0 时沿用普通训练。

下列配置使用 25 Hz 数据和 50 步动作段，最大延迟为 12 步，覆盖 480 毫秒。最大延迟应小于动作段长度，并按实际控制频率和推理耗时设置。10 Hz 橙子任务可设置为 9 步，并同步修改 `dataset.fps`、数据目录与部署配置。训练和验证使用相同的延迟范围。

```bash
# 单卡
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh --config configs/train_rtc.json --execute

# 四卡
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_ddp.sh --config configs/train_ddp_rtc.json --execute
```

两份配置默认从基础模型微调 1000 步。若已有兼容的混合检查点，在配置的 `train` 对象内增加 `"initial_checkpoint": "outputs/pi05_piper/checkpoints/step_001250"`，替换成实际目录。训练器核对基础模型、动作表示、相机、采样频率、分词器与 LoRA 配置，加载可训练参数，使用新优化器和新输出目录。恢复同一实验时用 `--resume`，恢复的训练状态优先。

四卡短测可加 `--stop-after 2`，恢复时去掉该参数并指定 `--resume outputs/pi05_piper_ddp_rtc/checkpoints/step_000002`。训练环境下可用 `python -m pytest -q tests/test_trained_rtc.py` 在 CPU 检查小模型前向、反向和动作生成。

## 过滤与统计

`dataset.outlier_filter.bounds` 配置六个关节和夹爪的物理范围。State 或 Action 任一维出现 NaN、Inf 或超范围值时，整帧被排除。包含异常帧的动作窗口也被排除；窗口保持原始时间索引，不跨轨迹拼接。末尾 padding 不参与损失。

将全部有效训练帧汇集后，逐维计算 State / Action 的全局 q01、q99、均值和标准差。验证轨迹不参与统计；范围内的少见动作保留。归一化统计随检查点保存，推理加载相同统计。

```bash
.venv-train/bin/python scripts/inspect_data.py \
  --config configs/train.json --output reports/data_manifest.json
```

该命令检查数据并生成本地统计清单，不修改数据。数据文件哈希随检查点记录，恢复训练时校验数据与配置。

## 环境与基础模型

```bash
bash scripts/setup_training.sh
.venv-train/bin/python scripts/fetch_assets.py --config configs/train.json
```

基础模型使用 `lerobot/pi05_base` 的固定提交，版本与 SHA256 在训练配置中指定。下载脚本获取模型与公开的 PaliGemma tokenizer，并核对模型哈希。默认保存到 `assets/pi05_base`。已有文件通过校验后直接复用。

## 参数更新与启动

| 模块 | 更新方式 |
|---|---|
| 视觉编码器、视觉投影、词嵌入 | 冻结 |
| 语言 Transformer attention / MLP | LoRA |
| 动作专家 Transformer 与 AdaRMS | 全量更新 |
| 动作输入输出映射、时间 MLP | 全量更新 |
| 未使用的动作专家词表输出头 | 冻结 |

可训练参数与 AdamW 状态使用 FP32，前向启用 BF16 autocast。训练参数包括 LoRA rank、各参数组学习率、批量大小、梯度累积、训练步数、保存间隔和动作窗口长度。

```bash
# 显示配置
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh --config configs/train.json

# 执行单卡训练
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh --config configs/train.json --execute

# 执行四卡训练
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_ddp.sh \
  --config configs/train_ddp.json --execute

# 从任意完整检查点恢复
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh --config configs/train.json \
  --resume outputs/pi05_piper/checkpoints/step_000500 --execute
```

有效批量大小为每卡 batch × 梯度累积 × GPU 数量。DDP 的进程数由 `NPROC_PER_NODE` 设置，需与训练配置 `train.world_size` 和可见 GPU 数量一致。默认值为 4。

恢复时使用原配置与数据。DDP 检查点同时保存各 rank 的随机数状态，恢复时保持 world size 一致。训练 worker 收到 `SIGUSR1` 后在完成当前更新时保存并继续，收到 `SIGTERM` 后保存并结束。

## 检查点

每份检查点包含 `trainable.safetensors`、`experiment.json`、`data_manifest.json`、`tokenizer.model`、优化器状态和随机数状态。保存完成后写入 `COMPLETE` 标记。模型内容为语言 LoRA、完整动作专家与映射层参数，推理还需要基础模型。

```python
from pi05_train.model import load_for_inference

policy, preprocess, postprocess = load_for_inference(
    "outputs/pi05_piper/checkpoints/step_000500",
    device="cuda:0",
    base_dir="assets/pi05_base",
    low_memory=True,
)
```

路径可指向任意训练步，目录无需使用固定名称。真机推理与 RTC 的接口要求见[推理说明](inference.md)。
