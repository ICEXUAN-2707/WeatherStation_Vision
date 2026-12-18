import torch
import torch.nn as nn

x = torch.tensor([
    [-1,3,-2,4],
    [5,6,1,2],
    [-2,4,7,1],
    [0,3,2,8]
],dtype=torch.float32)

x = x.unsqueeze(0).unsqueeze(0)

relu = nn.ReLU()
activated = relu(x)

# 最大池化
pool = nn.MaxPool2d(
    kernel_size=2,
    stride=2
)

output = pool(activated)

print("Original:")
print(x.squeeze())

print("After ReLU:")
print(activated.squeeze())

print("After Max Pooling:")
print(output.squeeze())

print("Input shape:", x.shape)
print("Output shape:", output.shape)