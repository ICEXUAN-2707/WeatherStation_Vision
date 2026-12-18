"""Build a fixed bird-positive subset of COCO val2017."""
import argparse
import hashlib
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("data/birds")
INDEX = Path("data/instances_val2017.json")
INDEX_URL = "https://raw.githubusercontent.com/eembc/mlmark/master/datasets/COCO2017/annotations/instances_val2017.json"
DIGEST = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def fetch(url, dest):
    temp = dest.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "180", "-o", str(temp), url], check=True)
    temp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if not INDEX.exists():
        fetch(INDEX_URL, INDEX)
    if hashlib.sha256(INDEX.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected annotation SHA256")
    coco = json.loads(INDEX.read_bytes())
    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] == 16:
            by_image[ann["image_id"]].append(dict(ann, category_id=1))
    candidates = sorted((im for im in coco["images"] if im["license"] in {4, 5}
                         and im["id"] in by_image and not any(a["iscrowd"] for a in by_image[im["id"]])),
                        key=lambda im: im["id"])
    random.Random(42).shuffle(candidates)
    images, hashes = [], []
    for im in candidates:
        path = ROOT / im["file_name"]
        if not path.exists():
            fetch("https://s3.amazonaws.com/images.cocodataset.org/val2017/" + path.name, path)
        with Image.open(path) as photo:
            photo.load()
            assert photo.size == (im["width"], im["height"])
            pixels = list(photo.convert("L").resize((9, 8)).getdata())
            dhash = sum((pixels[y*9+x] > pixels[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))
            if any((dhash ^ h).bit_count() <= 8 for h in hashes):
                continue
            canvas = photo.convert("RGB")
            for ann in by_image[im["id"]]:
                x, y, w, h = ann["bbox"]
                if not (0 <= x < x+w <= photo.width+0.01 and 0 <= y < y+h <= photo.height+0.01):
                    raise ValueError((path, ann["bbox"]))
                ImageDraw.Draw(canvas).rectangle((x, y, x+w, y+h), outline="orange", width=2)
            if len(images) < 3:
                canvas.save(ROOT / ("preview_" + path.name))
        images.append(im)
        hashes.append(dhash)
        if len(images) == (3 if args.sample else 96):
            break
    if args.sample:
        print(json.dumps(images, indent=2))
        return
    if len(images) < 10:
        raise ValueError("Insufficient eligible images")
    n = len(images)
    train, val = int(n * .7), int(n * .85)
    for split, rows in (("train", images[:train]), ("val", images[train:val]), ("test", images[val:])):
        annotations = [a for im in rows for a in by_image[im["id"]]]
        output = dict(info=coco["info"], licenses=coco["licenses"], images=rows, annotations=annotations,
                      categories=[dict(id=1, name="bird")])
        (ROOT / f"{split}.json").write_text(json.dumps(output), encoding="utf-8")
        print(split, len(rows), "birds", len(annotations), "small", sum(a["area"] < 32**2 for a in annotations))


if __name__ == "__main__":
    main()
