"""Detect objects in an image or a directory using Faster R-CNN."""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops import FrozenBatchNorm2d


def load_model(checkpoint, device):
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        names = state["categories"]
        backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None)
        model = FasterRCNN(backbone, num_classes=len(names), min_size=state["min_size"])
        for module in model.modules():
            if isinstance(module, FrozenBatchNorm2d):
                module.eps = 0.0
        model.load_state_dict(state["model"])
    else:
        names = weights.meta["categories"]
        model = fasterrcnn_resnet50_fpn(weights=weights, progress=False)
    return model.to(device).eval(), names


@torch.inference_mode()
def detect(model, names, image, device, threshold):
    tensor = to_tensor(image).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = model([tensor])[0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    rows = []
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for box, label, score in zip(*(result[k].cpu().tolist() for k in ("boxes", "labels", "scores"))):
        if score >= threshold:
            rows.append(dict(xyxy=box, category_id=label, category=names[label], score=score))
            draw.rectangle(box, outline="orange", width=3)
            draw.text(box[:2], f"{names[label]} {score:.2f}", fill="black", stroke_width=1, stroke_fill="white")
    return canvas, rows, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0,1]")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    paths = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not paths:
        parser.error("no input images")
    model, names = load_model(args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for path in paths:
        with Image.open(path) as source:
            canvas, rows, elapsed = detect(model, names, source.convert("RGB"), device, args.threshold)
        canvas.save(args.output_dir / (path.name + ".png"))
        records.append(dict(image=str(path), detections=rows, seconds=elapsed))
        print(path, len(rows), f"{elapsed:.3f}s", device)
    (args.output_dir / "results.json").write_text(json.dumps(dict(
        device=str(device), threshold=args.threshold, weights=str(args.checkpoint or "COCO_V1"),
        images=records), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
