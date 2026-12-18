"""Plot actual learning curves and compare held-out results."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from prepare_dataset import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    gt = json.loads((ROOT / "test.json").read_bytes())
    comparison = {}
    for name in ("baseline", "variant"):
        run = root / name
        records = json.loads((run / "history.json").read_bytes())
        plt.plot([r["epoch"] for r in records], [r["loss"] for r in records], label=name)
        result = json.loads((run / "test.json").read_bytes())
        metrics = result["metrics"]
        comparison[name] = {k:v for k,v in metrics.items() if k != "cases"}
        for kind in ("tp","fp","fn"):
            case = max(metrics["cases"], key=lambda r:r[kind])
            if case[kind] == 0:
                continue
            key = case["image_id"]
            image = next(r for r in gt["images"] if r["id"] == key)
            with Image.open(ROOT / image["file_name"]) as photo:
                canvas = photo.convert("RGB")
            draw = ImageDraw.Draw(canvas)
            for rows, color in ((gt["annotations"], "lime"), (result["predictions"], "orange")):
                for r in rows:
                    if r["image_id"] == key and r.get("score", 1) >= .5:
                        x,y,w,h = r["bbox"]
                        draw.rectangle((x,y,x+w,y+h), outline=color, width=2)
            canvas.save(run / f"case-{kind}-{key}.jpg")
    plt.xlabel("Epoch")
    plt.ylabel("Mean training loss")
    plt.legend()
    plt.savefig(root / "loss.png")
    (root / "comparison.json").write_text(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
