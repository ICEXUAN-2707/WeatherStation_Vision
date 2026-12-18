# 2026-12-17 交付清单与阶段验收

本轮代码基点 main / 51da773，未提交的工作包含原教学脚本和本轮实现。建议后续按 infer、data、experiment、docs 分阶段提交。运行时产物位于 Git 忽略的 outputs 和 data，迁移机器前需另行保存。

|验收项|状态|可核对的文件、运行证据或阻塞|
|---|---|---|
|1 环境|PARTIALLY_VERIFIED|docs/environment.md；outputs/audit/environment.log 本地 Overall PASS；云端需在当前会话复验|
|2 官方模型真实推理|VERIFIED|outputs/bird-0.5/results.json、outputs/station-0.5/results.json 及同目录 PNG|
|3 数据追溯|VERIFIED|docs/DATASETS.md；data/birds 下每个划分记录 license、flickr_url、coco_url、面积和标注|
|4 数据处理|VERIFIED|scripts/prepare_dataset.py；重跑得到相同数量与划分，outputs/audit/splits.jpg 是按划分制作的联系表|
|5 迁移训练与权重|PARTIALLY_VERIFIED|outputs/smoke、outputs/overfit 为小样本真实训练；正式基线需免费 Colab GPU|
|6 冻结测试集评估|BLOCKED|评估器已对小样本运行；正式模型待训练，测试集保留|
|7 控制变量实验|BLOCKED|notebooks/colab_training.ipynb 固定预算，仅改变输入短边；正式两组结果待回收|
|8 曲线指标与结果图|PARTIALLY_VERIFIED|预训练结果图与冒烟训练记录已生成；正式 loss.png 由 summarize.py 读取实际日志生成|
|9 错误分析|PARTIALLY_VERIFIED|report/report.tex 记录站点设备照片的飞机误检；微调模型的测试 FP/FN 待正式预测|
|10 交互展示|VERIFIED|scripts/demo.py；outputs/audit/demo.log 记录通过本机 Gradio 上传照片并导出含 5 个预测的 JSON|
|11 技术报告与架构|PARTIALLY_VERIFIED|report/report.tex 阶段稿，docs/ARCHITECTURE.md 含六幅 Mermaid 图；最终排版和结果章节待完成|
|12 复现说明|PARTIALLY_VERIFIED|README.md 与 outputs/colab-code.zip；已覆盖本地命令，云端全流程待实跑|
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
|EXP-BASE、EXP-SIZE / PENDING|Notebook 的 train 和 test 单元|需使用者启动 Colab GPU 并授权 Drive。保存 console.log、runtime.json、训练配置、best/last.pth、测试预测、比较表及错误案例|

本轮试验将前景收敛为鸟，主库用 COCO val2017 的合规小子集，以官方 COCO 权重初始化。图像 ID 去重和感知哈希为初筛；人工检查了划分联系表。小样本、正例筛选、同一数据源及单种子限制了可解释范围。本地站点样图源许可记录缺失，当前仅供本地推理演示。
