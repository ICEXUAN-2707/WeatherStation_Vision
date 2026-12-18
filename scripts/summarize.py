"""Plot actual learning curves and compare held-out results."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import csv
from PIL import Image, ImageDraw
from prepare_dataset import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    gt = json.loads((ROOT / "test.json").read_bytes())
    comparison = {}
    plt.figure(figsize=(7, 4.5))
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
    plt.tight_layout()
    plt.savefig(root / "loss.png", dpi=180)
    plt.close()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, name in zip(axes, ("baseline", "variant")):
        history = json.loads((root / name / "history.json").read_bytes())
        axis.plot([r["epoch"] for r in history], [r["AP"] for r in history], marker="o")
        axis.set(title=name, xlabel="Epoch", ylabel="Validation AP")
        axis.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(root / "validation_ap.png", dpi=180)
    plt.close(fig)
    labels = ["AP", "AP50", "APsmall", "precision", "recall"]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    x = range(len(labels))
    width = .36
    axis.bar([i-width/2 for i in x], [comparison["baseline"][k] for k in labels], width, label="Baseline")
    axis.bar([i+width/2 for i in x], [comparison["variant"][k] for k in labels], width, label="Variant")
    axis.set_xticks(list(x), labels)
    axis.set_ylim(0, 1)
    axis.legend()
    axis.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(root / "test_metrics.png", dpi=180)
    plt.close(fig)
    (root / "comparison.json").write_text(json.dumps(comparison, indent=2))
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["model", "AP", "AP50", "AP75", "APsmall", "APmedium", "APlarge",
                  "precision", "recall", "tp", "fp", "fn", "seconds_per_image"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name in ("baseline", "variant"):
            writer.writerow({"model": name, **comparison[name]})


if __name__ == "__main__":
    main()
