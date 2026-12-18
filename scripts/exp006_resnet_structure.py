import torch
from torchvision.models import resnet50

model = resnet50(weights=None)

model.eval()

print(model)

# 创建一张随机RGB图像
x = torch.rand(1, 3, 224, 224)

print("\nInput:", x.shape)

with torch.no_grad():

    x = model.conv1(x)
    print("Conv1:", x.shape)

    x = model.bn1(x)
    x = model.relu(x)

    x = model.maxpool(x)
    print("MaxPool:", x.shape)

    c2 = model.layer1(x)
    print("C2:", c2.shape)

    c3 = model.layer2(c2)
    print("C3:", c3.shape)

    c4 = model.layer3(c3)
    print("C4:", c4.shape)

    c5 = model.layer4(c4)
    print("C5:", c5.shape)