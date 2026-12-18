# WeatherStation_Vision

研究方向：基于 Faster R-CNN 的气象观测站环境干扰自动检测。
当前实现覆盖鸟类代理数据、预训练推理、迁移训练与评估。正式 GPU 结果以实际生成的 history.json 和 test.json 为准。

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
## 从项目根目录运行

在新克隆的 Windows 仓库根目录中执行以下命令。已有项目虚拟环境时，可从数据抽样步骤开始。

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:TORCH_HOME = "$PWD/data/weights"
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
& $py -m pip install -r requirements-local.txt pycocotools==2.0.11 gradio==6.33.1
& $py scripts/prepare_dataset.py --sample
& $py scripts/predict.py --input data/birds/000000456496.jpg --output-dir outputs/predict --threshold 0.5
& $py scripts/prepare_dataset.py
& $py scripts/experiment.py smoke --device cpu --min-size 320 --epochs 1 --out outputs/smoke
& $py scripts/demo.py
```

首次推理下载官方 COCO 权重。新克隆中 data/sample 需要自行放入图片，也可以将 --input 指向任意单图。训练生成的 best.pth 可传入推理程序和 Demo 的 --checkpoint。推理耗时包含网络前向及模型内部预处理和后处理，排除文件解码与叠框。结果图及 JSON 记录保存在 --output-dir。

## 云端实验

在新的 Colab GPU 运行时按顺序执行 Notebook。首个代码单元克隆仓库。Drive 授权成功后按轮持久化权重；遇到凭据传递错误时，结果保存在临时磁盘，请在关闭运行时前执行末尾下载单元。检查样本框和两张图的拟合记录后再运行正式训练。每组训练 4 轮，batch 为 1，SGD 学习率为 0.0025。[在 Colab 中打开](https://colab.research.google.com/github/ICEXUAN-2707/WeatherStation_Vision/blob/main/notebooks/colab_training.ipynb)

```bash
python scripts/experiment.py train --out runs/baseline --min-size 800
python scripts/experiment.py train --out runs/variant --min-size 960
python scripts/experiment.py test --out runs/baseline
python scripts/experiment.py test --out runs/variant
python scripts/summarize.py runs
```

恢复同一训练增加 --resume。每轮写 last.pth 和验证预测，按验证 AP 保存 best.pth。两组完成后各评估一次测试集。将 Drive 的 WeatherStation_Vision/v1 中 comparison.json、两组 history.json、test.json、案例图、loss.png、runtime.json、划分清单及 best.pth 返回本地，才能完成正式报告。

## 当前正式实验结果

2026-12-18 已完成 Tesla T4 单随机种子实验。800 短边基线测试 AP/AP50 为 0.1898/0.3102，Precision/Recall 为 0.600/0.250。960 短边变体分别为 0.2366/0.3208 和 0.500/0.333。变体单图推理时间增加约 10.4%，峰值显存增加约 23.1%。测试集仅 5 张图，且没有 COCO small 面积目标，不能据此声称小目标改善或真实站点泛化。完整指标与案例见 docs/DELIVERY.md。

正式报告 PDF 位于 report/WeatherStation_Vision_Report.pdf。可复核的约 1.7 MB 轻量证据包位于 report/experiment-evidence.zip，包含数据清单、配置、哈希、逐轮指标、测试预测、误差案例和图表，不含模型权重。模型权重仅留存于 Colab 运行目录时，请及时另行下载 Drive 中的 best.pth；续训需要 last.pth。

工程计划、数据来源、结构图和代码导读见 docs/；scripts/ 包含教学实验与科研入口；data/ 和 outputs/ 为本地数据与运行证据，Git 忽略大文件。报告源位于 report/。
