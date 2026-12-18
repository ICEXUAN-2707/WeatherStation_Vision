# 从图像到实验指标

|问题|阅读入口|观察方法|
|---|---|---|
|像素如何进入模型|exp001 与 predict.detect|HWC 转换为 CHW 浮点数，模型内部再归一化与缩放。输出框被映射回原图坐标。|
|小目标特征从哪里来|exp006、exp007|C2 至 C5 的空间尺寸逐级减半。FPN 用侧向卷积统一通道，逐级上采样相加。|
|候选框如何进入预测头|torchvision 的 RegionProposalNetwork.forward、MultiScaleRoIAlign.forward|Anchor 在各层滑动，RPN 回归偏移并估计前景概率。RoI Align 通过双线性插值把不同大小的候选区变为固定形状。|
|为什么同一只鸟可能有多个框|exp008 与 predict.detect|交集面积除以并集面积得到 IoU。NMS 按分数抑制重叠候选。CLI 的 threshold 是 NMS 后的分数筛选。|
|如何学习一个新类别|experiment.Birds、experiment.main|COCO 的 xywh 转 xyxy；标签 1 是鸟，0 留给背景。替换预测头后，四项损失的和通过反向传播更新参数。|
|如何判定预测命中|experiment.evaluate|在每张图内按分数匹配真实框。TP/(TP+FP) 表示查准率，TP/(TP+FN) 表示查全率。工作点固定 score≥0.5、匹配 IoU≥0.5。COCO AP 汇总不同召回率和 IoU，不在固定分数阈值处计算。|
|如何解释尺度结果|prepare_dataset 与 summarize|用原始标注 area 进行 COCO 尺度分组。单类别 AP 等于 mAP。缺少对应目标时 COCO 返回 -1，不能写成 0。|

训练入口与评估函数属于科研代码。predict.main、demo.main、Notebook 的 Drive 挂载和打包属于运行辅助。该流程也可用于其他具备明确框标注的室外巡检目标，迁移前需重新审查类别与数据来源。
