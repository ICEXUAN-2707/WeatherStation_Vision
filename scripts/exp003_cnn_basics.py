import torch
import torch.nn as nn

image = torch.tensor([
    [10,10,10,200,200],
    [10,10,10,200,200],
    [10,10,10,200,200],
    [10,10,10,200,200],
    [10,10,10,200,200]
],dtype=torch.float32)

x = image.unsqueeze(0).unsqueeze(0)

print("Input shape:", x.shape)

conv = nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=3,
    stride=1,
    padding=0,
    bias=False
)

kernel = torch.tensor([
    [-1,0,1],
    [-1,0,1],
    [-1,0,1]
],dtype=torch.float32)

with torch.no_grad():
    conv.weight.copy_(
        kernel.reshape(1,1,3,3)
    )
    
output = conv(x)

print("Kernel shape:", conv.weight.shape)
print("Output shape:", output.shape)
print("Output:", output)