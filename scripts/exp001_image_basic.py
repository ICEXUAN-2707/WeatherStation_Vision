import cv2
import matplotlib.pyplot as plt
import torch

image = cv2.imread("data/sample/sample.jpg")

if image is None:
    raise FileNotFoundError("Image not found")

print("Image type:",type(image))
print("Image shape:", image.shape)
print("Data type:", image.dtype)
print("Pixel range:", image.min(), image.max())

print("First pixel:",image[0,0])

rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


#分离 RGB 三个通道
r,g,b = cv2.split(rgb)

fig,axes = plt.subplots(1,4,figsize=(16,4))

axes[0].imshow(rgb)
axes[0].set_title("Original")

axes[1].imshow(r,cmap="gray")
axes[1].set_title("Red channel")
                  
axes[2].imshow(g,cmap="gray")
axes[2].set_title("Green channel")

axes[3].imshow(b,cmap="gray")
axes[3].set_title("Blue channel")

for ax in axes:
    ax.axis("off")
    

tensor = torch.from_numpy(rgb.copy())

print("Original Tensor shape:", tensor.shape)

# 8. 调整维度顺序
tensor = tensor.permute(2, 0, 1)

# 9. 转换为浮点数，并缩放至 [0, 1]
tensor = tensor.float() / 255.0

print("Model input shape:", tensor.shape)
print("Tensor dtype:", tensor.dtype)
print("Tensor range:", tensor.min(), tensor.max())

plt.tight_layout()
plt.savefig("outputs/exp001/rgb_channels.png",dpi=300)
plt.show()