import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

image = cv2.imread("data/sample/sample.jpg")

if image is None:
    print("Image not found")
    exit()
    
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Original image shape:", image.shape)
print("Gray image shape:",gray.shape)

#手动构造四种卷积核
#垂直边缘检测
kernel_x = np.array([
    [-1,0,1],
    [-1,0,1],
    [-1,0,1]
],dtype=np.float32)

#水平边缘检测
kernel_y = np.array([
    [-1,-1,-1],
    [0,0,0],
    [1,1,1]
],dtype=np.float32)

#均值模糊
kernel_blur = np.ones((3,3),dtype=np.float32) / 9

#图像锐化
kernel_sharp = np.array([
    [0,-1,0],
    [-1,5,-1],  
    [0,-1,0]
],dtype=np.float32)

edge_x = cv2.filter2D(gray,cv2.CV_32F,kernel_x)
edge_y = cv2.filter2D(gray,cv2.CV_32F,kernel_y)

blur = cv2.filter2D(gray,-1,kernel_blur)
sharp = cv2.filter2D(gray,-1,kernel_sharp)

edge_x = cv2.convertScaleAbs(edge_x)
edge_y = cv2.convertScaleAbs(edge_y)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0, 0].imshow(gray, cmap="gray")
axes[0, 0].set_title("Original Gray")

axes[0, 1].imshow(edge_x, cmap="gray")
axes[0, 1].set_title("Vertical Edges")

axes[0, 2].imshow(edge_y, cmap="gray")
axes[0, 2].set_title("Horizontal Edges")

axes[1, 0].imshow(blur, cmap="gray")
axes[1, 0].set_title("Blur")

axes[1, 1].imshow(sharp, cmap="gray")
axes[1, 1].set_title("Sharpen")

axes[1, 2].imshow(
    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
)
axes[1, 2].set_title("Original RGB")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output_dir = Path("outputs/exp002")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "convolution_results.png",
    dpi=200
)

plt.show()