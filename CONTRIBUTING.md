# 贡献

提交问题时说明运行系统、Python、PyTorch、CUDA、LeRobot 版本，以及复现命令。设备问题同时说明 CAN、相机后端和手柄连接方式。

代码修改通过 Pull Request 提交，并说明行为变化和测试范围。测试命令见 [docs/collection.md](docs/collection.md) 与 [docs/inference.md](docs/inference.md)。

提交内容仅包含源码、依赖、配置示例和文档。数据集、模型、标定姿态、日志、视频与实验结果保存在本地。推送前执行：

```bash
python3 scripts/check_release.py
git diff --check
```
