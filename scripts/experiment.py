"""Train and evaluate the single-class bird detector on the prepared subset."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

from predict import load_model
from prepare_dataset import ROOT


class Birds(Dataset):
    def __init__(self, split):
        self.coco = COCO(str(ROOT / f"{split}.json"))
        self.ids = sorted(self.coco.imgs)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        key = self.ids[index]
        with Image.open(ROOT / self.coco.imgs[key]["file_name"]) as image:
            tensor = to_tensor(image.convert("RGB"))
        boxes = torch.tensor([ann["bbox"] for ann in self.coco.imgToAnns[key]], dtype=torch.float32)
        boxes[:, 2:] += boxes[:, :2]
        return tensor, dict(boxes=boxes, labels=torch.ones(len(boxes), dtype=torch.int64))


@torch.inference_mode()
def evaluate(model, data, device, dest):
    predictions = []
    seconds = []
    model.eval()
    for key, (image, _) in zip(data.ids, data):
        image = image.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = model([image])[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter()-start)
        for (x, y, x2, y2), score in zip(result["boxes"].tolist(), result["scores"].tolist()):
            predictions.append(dict(image_id=key, category_id=1, bbox=[x,y,x2-x,y2-y], score=score))
    detections = data.coco.loadRes(predictions) if predictions else COCO()
    if not predictions:
        detections.dataset = dict(data.coco.dataset, annotations=[])
        detections.createIndex()
    ev = COCOeval(data.coco, detections, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    tp = fp = fn = 0
    cases = []
    for row in ev.evalImgs:
        if row is None or row["aRng"] != ev.params.areaRng[0]:
            continue
        selected = [i for i,s in enumerate(row["dtScores"]) if s >= .5 and not row["dtIgnore"][0,i]]
        hits = sum(bool(row["dtMatches"][0,i]) for i in selected)
        misses = int(sum(~row["gtIgnore"].astype(bool))) - hits
        tp += hits
        fp += len(selected)-hits
        fn += misses
        cases.append(dict(image_id=int(row["image_id"]),tp=hits,fp=len(selected)-hits,fn=misses))
    metrics = dict(zip(["AP","AP50","AP75","APsmall","APmedium","APlarge"],ev.stats[:6].tolist()))
    metrics.update(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1),
                   seconds_per_image=sum(seconds)/len(seconds), cases=cases)
    dest.write_text(json.dumps(dict(metrics=metrics,predictions=predictions)), encoding="utf-8")
    return metrics["AP"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke","overfit","train","test"])
    parser.add_argument("--min-size", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--device", default="cuda", choices=["cpu","cuda"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    config = dict(mode=args.mode, resolution=args.min_size, batch_size=1, seed=42, lr=.0025,
                  momentum=.9, weight_decay=.0005, epochs=args.epochs, device=str(device),
                  command=sys.argv, torch_version=str(torch.__version__),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  splits={p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.json")})
    torch.manual_seed(42)
    if args.mode == "test":
        model, _ = load_model(args.out / "best.pth", device)
        evaluate(model, Birds("test"), device, args.out / "test.json")
        return
    train = Birds("train")
    validation = Birds("val")
    if args.mode in ("smoke","overfit"):
        train.ids = train.ids[:2]
        validation = train
    latest = args.out / "last.pth"
    if args.resume:
        model, _ = load_model(latest, device)
    else:
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT, min_size=args.min_size)
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features, 2)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.0025, momentum=.9, weight_decay=.0005)
    start, best, history = 0, -1., []
    if args.resume:
        saved = torch.load(latest, map_location=device, weights_only=True)
        if saved["min_size"] != args.min_size:
            raise ValueError("Resolution changed during resume")
        optimizer.load_state_dict(saved["optimizer"])
        start, best, history = saved["epoch"], saved["best"], saved["history"]
    elif latest.exists():
        raise FileExistsError("Use --resume or a new output directory")
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    for epoch in range(start, args.epochs):
        torch.manual_seed(42+epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        loader = DataLoader(train, batch_size=1, shuffle=True, collate_fn=list)
        model.train()
        losses = []
        for batch in loader:
            images, targets = zip(*batch)
            terms = model([x.to(device) for x in images],
                          [{k:v.to(device) for k,v in t.items()} for t in targets])
            loss = sum(terms.values())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        ap = evaluate(model, validation, device, args.out / f"val-{epoch+1}.json")
        history.append(dict(epoch=epoch+1, loss=sum(losses)/len(losses), AP=ap,
                            epoch_seconds=time.perf_counter()-started,
                            peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None))
        print(history[-1], flush=True)
        state = dict(model=model.state_dict(), min_size=args.min_size, categories=["background","bird"])
        if ap > best:
            torch.save(state, args.out / "best.tmp")
            os.replace(args.out / "best.tmp", args.out / "best.pth")
            best = ap
        torch.save(dict(state, optimizer=optimizer.state_dict(), history=history, epoch=epoch+1, best=best),
                   args.out / "last.tmp")
        os.replace(args.out / "last.tmp", latest)
        (args.out / "history.json").write_text(json.dumps(history))


if __name__ == "__main__":
    main()
