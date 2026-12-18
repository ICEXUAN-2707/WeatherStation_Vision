# 2026-12-18 交付清单与阶段验收

本轮代码基点 main / 51da773，未提交的工作包含原教学脚本和本轮实现。建议后续按 infer、data、experiment、docs 分阶段提交。运行时产物位于 Git 忽略的 outputs 和 data，迁移机器前需另行保存。

|验收项|状态|可核对的文件、运行证据或阻塞|
|---|---|---|
|1 环境|PARTIALLY_VERIFIED|docs/environment.md；outputs/audit/environment.log 本地 Overall PASS；云端需在当前会话复验|
|2 官方模型真实推理|VERIFIED|outputs/bird-0.5/results.json、outputs/station-0.5/results.json 及同目录 PNG|
|3 数据追溯|VERIFIED|docs/DATASETS.md；data/birds 下每个划分记录 license、flickr_url、coco_url、面积和标注|
|4 数据处理|VERIFIED|scripts/prepare_dataset.py；重跑得到相同数量与划分，outputs/audit/splits.jpg 是按划分制作的联系表|
|5 迁移训练与权重|VERIFIED（GPU训练）|outputs/colab-v1/baseline、variant 的真实4轮日志、配置、峰值显存；权重未包含在用户提供的证据包|
|6 冻结测试集评估|VERIFIED（5图小样本）|outputs/colab-v1/{baseline,variant}/test.json。测试集与 COCO 预训练数据同源|
|7 控制变量实验|VERIFIED（单随机种子探索）|同划分、同训练预算，仅改变输入短边800/960。小目标测试实例为0，不能检验小目标提升|
|8 曲线指标与结果图|VERIFIED|outputs/colab-v1/loss.png、validation_ap.png、test_metrics.png|
|9 错误分析|VERIFIED（有限样本）|输出案例显示 ID 70774 两组均漏检8只；FP/FN见逐图预测和案例图|
|10 交互展示|VERIFIED|scripts/demo.py；outputs/audit/demo.log记录本机上传和JSON导出|
|11 技术报告与架构|PARTIALLY_VERIFIED|report/report.tex已纳入真实指标并成功编译4页；PDF版面已初检。需结合课程模板复核与定稿|
|12 复现说明|PARTIALLY_VERIFIED|README.md、Colab Notebook 和输出数据划分齐全；应按提交记录对照云端源码哈希|
|13 学习导读|VERIFIED|docs/LEARNING_GUIDE.md 对应实际函数及评价协议|
|14 证据边界|VERIFIED|正式测试指标与对照结论均标为待验证；已有 CPU 结果标为 SMOKE_TEST|

## 实验台账

|编号 / 类型|命令与设置|结果|
|---|---|---|
|EXP-001 至 008 / SMOKE_TEST|scripts/ 下对应教学脚本|outputs/audit/ 含各脚本日志；008 再次实测 IoU 0.6807，NMS [0,2]|
|EXP-009A/C / REAL|predict.py --input data/birds/000000456496.jpg，分别取 --threshold 0.3、0.5、0.7|鸟框 4、3、3；模型全部类别共 6、5、5 框；CPU 前向 6.490、6.560、6.236 秒，单次观测|
|EXP-009B/C / REAL|predict.py --input data/sample，阈值同上|站点输出 3、1、0 框；CPU 前向 15.578、12.947、13.574 秒|
|DATA-01 / REAL|prepare_dataset.py --sample 后运行 prepare_dataset.py|确认示例框覆盖真实鸟；train/val/test 为 22/5/5 图、36/6/12 框，其中小目标 9/2/8；图像 ID 两两不交|
|TRAIN-01 / SMOKE_TEST|experiment.py smoke --device cpu --min-size 320 --epochs 1 --out outputs/smoke，随后 --resume --epochs 2|第 1 轮 loss 1.04271，第 2 轮 0.61588。首轮曾因 NumPy 整数写入 JSON 失败，原始失败日志与修复复跑日志均保留。恢复测试改为直接读取本地 checkpoint|
|TRAIN-02 / SMOKE_TEST|experiment.py overfit --device cpu --min-size 320 --epochs 12 --out outputs/overfit|使用相同两张训练图评估拟合趋势。逐轮 loss/AP/用时见 history.json|
|EXP-BASE、EXP-SIZE / REAL|Colab Tesla T4，种子42，4轮，800/960短边|对比指标见下表，模型权重未随轻量结果包回收|

|测试指标|800基线|960变体|
|---|---:|---:|
|AP@[.50:.95]|0.1898|0.2366|
|AP50|0.3102|0.3208|
|AP75|0.2574|0.2574|
|APsmall|N/A（测试无small实例）|N/A（测试无small实例）|
|APmedium / APlarge|0.6505 / 0.4267|0.7515 / 0.6195|
|Precision / Recall（分数阈值0.5）|0.600 / 0.250|0.500 / 0.333|
|TP / FP / FN|3 / 2 / 9|4 / 4 / 8|
|单图前向时间（秒）|0.2356|0.2601|
|峰值GPU显存（GiB）|1.43|1.76|

变体AP高0.0469、召回高0.083，Precision低0.100，FP多2个，推理慢约10.4%，峰值显存增约23.1%。测试集只有5张图，图70774贡献8个FN；单随机种子不可宣称显著性。测试没有小目标实例，不能支持小目标改进结论。详情见report/report.tex与outputs/colab-v1/。

本轮试验将前景收敛为鸟，主库用 COCO val2017 的合规小子集，以官方 COCO 权重初始化。图像 ID 去重和感知哈希为初筛；人工检查了划分联系表。小样本、正例筛选、同一数据源及单种子限制了可解释范围。本地站点样图源许可记录缺失，当前仅供本地推理演示。


## ??? Demo ??

?? checkpoints/ ????data/weights ?? torchvision COCO ??????160 MiB????????????????????? best.pth ??????Gradio????????JSON???CPU?????????Colab???? baseline/best.pth ? variant/best.pth ?? checkpoints/???????? last.pth??????COCO?????????
