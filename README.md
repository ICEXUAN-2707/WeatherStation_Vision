# WeatherStation_Vision

研究方向：基于 Faster R-CNN 的气象观测站环境干扰自动检测。
当前为 G0 工程初始化阶段，仅验证跨设备计算环境，不进行训练或下载数据、预训练权重。

## 环境验证

在项目根目录使用现有虚拟环境（PowerShell）：

```powershell
.\.venv\Scripts\python.exe scripts/environment_check.py --device auto
.\.venv\Scripts\python.exe scripts/environment_check.py --device cpu
.\.venv\Scripts\python.exe scripts/environment_check.py --device cuda
```

默认 auto 在 CUDA 可用时选择 CUDA，否则选择 CPU。显式指定不可用的 CUDA 会报错并返回 1。
脚本输出系统与依赖版本，验证所选设备的矩阵乘法和 torchvision NMS；必需项失败返回 1，全部通过返回 0。
脚本不安装依赖、不下载文件。

`scripts/environment_check.py` 为验证入口；`docs/environment.md` 记录验证边界。
`requirements-local.txt` 是已有本地 CPU 依赖快照，保留原样，不用于配置 Colab CUDA 环境。
云端验证后应独立导出 `requirements-colab.txt`，并记录对应运行时与 GPU 信息。
原有 `.gitnore` 拼写错误，已保留；实际生效的是新增的 `.gitignore`。
