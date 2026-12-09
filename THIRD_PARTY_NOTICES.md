# 第三方来源与许可

本项目代码采用 Apache-2.0，第三方部分保留其原始许可。

| 项目 | 使用范围 | 版本与许可 |
|---|---|---|
| [Gamepad_PiPER](https://github.com/kehuanjack/Gamepad_PiPER) | 手柄运动映射与工具坐标系位姿计算，位于 `piper_pi05/_vendor/gamepad_piper` | 提交 `aa00c80e100d687a5f4a386b79b83ece06b3a30f`，MIT；随附 [LICENSE](piper_pi05/_vendor/gamepad_piper/LICENSE) 和 [UPSTREAM.json](piper_pi05/_vendor/gamepad_piper/UPSTREAM.json) |
| [piper_ros](https://github.com/agilexrobotics/piper_ros) | `piper_pi05/native/piper_kinematics.urdf` 的运动学链，去除几何和惯性信息 | MIT；随附 [许可](licenses/piper_ros-MIT.txt)，来源文件哈希见 [provenance.json](piper_pi05/native/provenance.json) |
| [Transformers](https://github.com/huggingface/transformers/tree/dcddb970176382c0fcf4521b0c0e6fc15894dfe0) | π0.5 模型依赖；`graph_simplify.py` 的 Gemma / SigLIP attention 改编 | 固定提交 `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`，Apache-2.0 |
| [LeRobot](https://github.com/huggingface/lerobot/tree/v0.4.4) | Dataset v3、π0.5、归一化处理器与 RTC 前缀引导 | 0.4.4，Apache-2.0 及上游附带的第三方声明；通过依赖安装 |
| [RLinf](https://github.com/RLinf/RLinf/tree/7a150695fb9a8b7750a316a408c0c9c7f76f8d47) | RECAP 回报、价值模型、优势标注、OpenPI CFG 训练和采样 | Apache-2.0，通过外部检出调用 |
| [Piper SDK](https://github.com/agilexrobotics/piper_sdk) | CAN 通信与机械臂接口 | 0.6.1，MIT；通过依赖安装 |

TRAC-IK、KDL、ROS 2、PyTorch、PEFT 和 Triton 通过系统环境或依赖安装，遵循各自发行包中的许可。本仓库提供 TRAC-IK 调用接口源码，编译结果由使用者本地生成。

基础模型由 [lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base) 获取，tokenizer 来自 [Big Vision](https://github.com/google-research/big_vision)。使用模型和 tokenizer 时遵循各自上游条款。仓库不包含这些资产。
