import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(42)

# 创建32张随机灰度图
x = torch.rand(32, 1, 16, 16)

# 我们希望网络学会的目标卷积核
target_kernel = torch.tensor([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
], dtype=torch.float32).reshape(1, 1, 3, 3)

# 生成正确答案
target = F.conv2d(x, target_kernel)

# 创建一个随机初始化的卷积层
model = nn.Conv2d(1, 1, 3, bias=False)

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1
)

print("Initial kernel:")
print(model.weight.detach().squeeze())

loss_history = []

# 开始学习
for epoch in range(500):

    prediction = model(x)

    loss = criterion(prediction, target)
    
    loss_history.append(loss.item())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {loss.item():.6f}"
        )

print("\nLearned kernel:")
print(model.weight.detach().squeeze())

print("\nTarget kernel:")
print(target_kernel.squeeze())

plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Kernel Learning Loss")
plt.yscale("log")
plt.grid()
plt.show()