import torch
from torchvision.models import resnet50
from torchvision.ops import FeaturePyramidNetwork

# 1. 创建ResNet50
model = resnet50(weights=None)
model.eval()

# 2. 创建测试图像
x = torch.rand(1, 3, 640, 640)

# 3. 提取ResNet不同层级的特征
with torch.no_grad():

    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)

    c2 = model.layer1(x)
    c3 = model.layer2(c2)
    c4 = model.layer3(c3)
    c5 = model.layer4(c4)

features = {
    "C2": c2,
    "C3": c3,
    "C4": c4,
    "C5": c5
}

print("Before FPN:")

for name, feature in features.items():
    print(name, feature.shape)
    
    # 4. 创建FPN模块
fpn = FeaturePyramidNetwork(
    in_channels_list=[256, 512, 1024, 2048],
    out_channels=256
)

fpn.eval()

# 5. 执行多尺度特征融合
with torch.no_grad():
    pyramid = fpn(features)

print("\nAfter FPN:")

for name, feature in pyramid.items():
    print(name, feature.shape)