# Xbox 采集与数据管理

## 环境与设备

采集运行在连接 Piper 的 Linux 本地图形桌面。需要 SocketCAN、两路 RGB 相机、Xbox 兼容 SDL 手柄和 Python 3.10。系统需安装 C++ 编译工具、CMake、FFmpeg 和中文字体；中文界面可使用 Noto Sans CJK。

末端控制使用 TRAC-IK 2.2.0、KDL 和 ROS 2 Humble 的库。准备对应环境后执行：

```bash
PIPER_ROS_PREFIX=/opt/ros/humble \
PIPER_ROS_WORKSPACE="$HOME/piper_ws" bash scripts/install.sh
```

`scripts/build_ik.sh` 构建进程内 C++ 接口，不启动 ROS 节点。已有 IK 库安装在其他目录时，调整上述路径。单独重建使用 `bash scripts/build_ik.sh`。

修改 `config/keyboard.yaml`：

- `robot.can_name`：CAN 接口名称；设备使用 1 Mbit/s。
- `robot.gripper_open_m`、`gripper_closed_m`：夹爪实测行程端点，采集和推理保持一致。
- `cameras.image`、`cameras.image2`：固定相机和腕部相机。示例 `/dev/video0`、`/dev/video2` 需替换为本机 RGB 设备。
- `teleop`：速度、关节限位、工作空间和 TCP。URDF 默认 TCP 相对 `link6` 平移 0.09755 m、绕 Y 轴旋转 π，需与实际工具一致。

OpenCV 配置支持 V4L2 路径；RealSense 可使用 `backend: realsense` 和 `serial`，并在采集环境安装 `pyrealsense2`。两路 RGB 保存为 256 × 256，控制循环默认 50 Hz，数据默认 25 FPS。

```bash
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
.venv/bin/python -m piper_pi05.cli inspect
.venv/bin/python -m piper_pi05.cli gamepad-test
```

`inspect` 读取设备状态；手柄测试仅显示输入。部署前设置本机回位姿态：

```bash
.venv/bin/python -m piper_pi05.cli save-start
```

姿态写入 `config/start_pose.json`，该文件不纳入 Git。`go-start` 会执行回位并闭合夹爪。

## 采集

```bash
.venv/bin/python -m piper_pi05.cli collect --input gamepad \
  --task "Pick up the object and place it in the box" \
  --dataset-root datasets/piper_joint_absolute
```

启动默认回到已保存姿态并闭合夹爪；使用 `--no-startup-return` 可跳过启动回位。结束录制后仍会回位。输入须处于中位且窗口保持焦点。运动期间保持回位路径畅通，实体急停用于处理紧急情况。

| 操作 | 功能 |
|---|---|
| 左摇杆上下、左右 | 沿底座 X、Y 平移 |
| 右摇杆上下、左右 | 沿底座 Z 平移、绕 Z 旋转 |
| 十字键左右、上下 | 绕底座 X、Y 旋转 |
| LT / RT | 闭合 / 张开夹爪 |
| RB | 降至配置中的精细速度 |
| Y | 使能手动控制 |
| A | 开始录制；再次按下结束并回位 |
| X | 确认已结束的轨迹成功并暂存 |
| Start | 提交当前批次 |
| B / 空格 | 停止运动和录制，保留当前轨迹 |
| Select + Y | 丢弃当前轨迹并回位 |
| Esc | 退出 |

默认每 20 条成功轨迹统一编码和写入；`--batch-size 1` 改为逐条保存。手柄参数见 `config/gamepad_agilex.yaml`，包括坐标系、死区、轴方向和响应曲线。默认使用末端控制，经过 IK 下发绝对关节目标。键盘采集省略 `--input gamepad`，关节 Jog 使用 `--control-mode joint`。

## 数据格式与处理

```text
observation.images.image   固定相机 RGB
observation.images.image2  腕部相机 RGB
observation.state          [q1, q2, q3, q4, q5, q6, gripper]
action                     [q1_target, ..., q6_target, gripper_target]
task                       语言指令
```

状态和动作均为 7 维 float32。前六维为弧度，夹爪为 0 到 1。保存的动作是量化后实际发送的目标。数据按 LeRobot Dataset v3 保存，原始记录保存在同名 `.raw` 目录。原始记录包含机器人与相机时间戳、命令发送时间和图像序号。

```bash
.venv/bin/python -m piper_pi05.cli validate --dataset-root datasets/piper_joint_absolute
.venv/bin/python -m piper_pi05.cli replay --dataset-root datasets/piper_joint_absolute --episode 0
.venv/bin/python -m piper_pi05.cli check-pi05 --dataset-root datasets/piper_joint_absolute
.venv/bin/python -m piper_pi05.cli recover --dataset-root datasets/piper_joint_absolute
.venv/bin/python -m piper_pi05.cli recover --dataset-root datasets/piper_joint_absolute --flush-batch
```

恢复单条轨迹使用 `recover --episode ID --save-success` 或 `--discard`。训练阶段的物理过滤和全局统计见[训练说明](training.md)。

## Mock 与测试

```bash
SDL_VIDEODRIVER=dummy .venv/bin/python -m piper_pi05.cli collect \
  --mock --control-mode joint --task "Mock collection" \
  --demo-episodes 2 --demo-frames 20 --dataset-root datasets/mock_check

SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/python -m pytest -q \
  --ignore=tests/test_cuda_graph.py --ignore=tests/test_graph_simplify.py \
  --ignore=tests/test_rtc_parameters.py --ignore=tests/test_checkpoint_paths.py
```

末端控制测试需要先构建 IK 接口。CUDA 与 RTC 前缀测试使用推理环境，见[推理说明](inference.md)。
