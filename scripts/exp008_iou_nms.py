import torch
from torchvision.ops import box_iou,nms

gt = torch.tensor([
    [0.,0.,100.,100.]
])

boxes = torch.tensor([
    [0.,0.,100.,100.],
    [10.,10.,110.,110.],
    [200.,200.,300.,300.]
])

ious = box_iou(boxes,gt)

print("IoUs:")
print(ious)

scores = torch.tensor([0.95,0.85,0.80])

keep = nms(boxes,scores,iou_threshold=0.5)

print("Kept indices:",keep)
print("Kept boxes:",boxes[keep])