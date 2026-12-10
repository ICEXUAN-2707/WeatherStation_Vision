# 计算环境记录

## 本地：本次实际验证（2026-12-10）

- 系统：Windows-11-10.0.26200-SP0；PowerShell。
- Python：3.12.10；解释器：`D:\Projects\WeatherStation_Vision\.venv\Scripts\python.exe`。
- torch：2.15.0+cpu；torchvision：0.29.2+cpu。
- OpenCV：5.1.0；NumPy：2.5.4；Pillow：13.0.0；Matplotlib：3.11.2。
- CUDA available=False；PyTorch CUDA build=None。
- auto 与 cpu 模式均选择 CPU，矩阵结果为 `[[7.0, 10.0], [15.0, 22.0]]`，NMS 保留索引 `[0, 2]`，Overall PASS。
- cuda 模式实际输出 `[FAIL] Device selection: CUDA requested but unavailable; this environment requires a CUDA-capable GPU and compatible PyTorch build.`，进程退出码为 1，符合预期。
- 任务文件说明使用 VS Code、无 NVIDIA GPU；本次未独立核查编辑器与物理硬件清单。

## 云端：任务文件提供的信息，非本次复验

- Google Colab；曾成功识别 NVIDIA Tesla T4。
- 报告的 PyTorch 版本：2.14.1+cu130；CUDA available=True。
- 待验证：当前运行时是否仍为上述配置、Python 和全部依赖版本、显存容量、CUDA 构建版本、GPU 矩阵乘法和 NMS 是否通过。
- 本次没有连接或运行 Colab，不将用户提供的记录标记为本次实测。

## 复现与依赖管理

本地使用 README 中三条命令；每次执行后可用 `$LASTEXITCODE` 查看退出码。
Colab 在项目根目录运行 `python scripts/environment_check.py --device auto` 和 `--device cuda`。
GPU 信息查询成功并不代表 torchvision CUDA 算子可用，必须通过实际 NMS 测试。

保留已有 `requirements-local.txt`，仅作本地 CPU 快照。云端验证后单独导出 `requirements-colab.txt` 并记录日期、GPU 和运行时；不要直接把本地 CPU 快照安装到 CUDA 环境。本次不安装或修改依赖。

矩阵测试通过 `torch.testing.assert_close` 比较已知答案；NMS 使用两个重叠框和一个独立框，预期抑制低分重叠框。各阶段异常打印 FAIL，任何必需项失败均以 1 退出。

`.gitignore` 已通过 `git check-ignore` 验证虚拟环境、数据目录、模型权重、缓存和 `.env` 示例路径；原有误命名的 `.gitnore` 保留。
