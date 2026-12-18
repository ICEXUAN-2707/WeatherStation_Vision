# 技术路线与模块

```mermaid
flowchart LR
A[气象站巡检问题] --> B[用鸟类框定义代理任务] --> C[数据检查] --> D[迁移训练] --> E[冻结测试集评价] --> F[案例展示]
```

```mermaid
flowchart LR
I[RGB tensor] --> R[ResNet50-FPN] --> P[RPN Anchor 分类回归] --> B[候选框]
R --> A[多尺度 RoI Align]
B --> A --> H[分类与框回归] --> N[按类 NMS]
```

```mermaid
flowchart BT
C2 --> C3 --> C4 --> C5
C5 --> P5 -->|上采样| P4 -->|上采样| P3 -->|上采样| P2
C2 -->|侧向卷积| P2
C3 -->|侧向卷积| P3
C4 -->|侧向卷积| P4
P5 --> Pool[池化特征]
```

```mermaid
flowchart LR
A[COCO val2017] --> B[许可与鸟框过滤] --> C[图像校验与去重] --> D[固定种子划分] --> E[Birds 生成 xyxy 和标签]
```

```mermaid
flowchart LR
A[训练图像与框] --> B[RPN 和预测头损失] --> C[SGD] --> D[验证集 AP 选模] --> E[best.pth] --> F[冻结测试集 COCOeval]
```

```mermaid
flowchart LR
A[文件或上传图片] --> B[predict.detect] --> C[按分数筛选] --> D[绘制框与标签]
C --> E[JSON 与设备耗时]
D --> F[CLI 或 Gradio]
```
