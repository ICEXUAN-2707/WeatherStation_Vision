"""Local-only Gradio interface. Choose the checkpoint when launching."""
import argparse
import json
import tempfile
from pathlib import Path

import gradio as gr
import torch
from predict import detect, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, names = load_model(args.checkpoint, device)

    def preview(image, threshold):
        if image is None:
            raise gr.Error("请先上传图片")
        canvas, rows, seconds = detect(model, names, image.convert("RGB"), device, threshold)
        result = dict(device=str(device), count=len(rows), seconds=seconds, threshold=threshold, detections=rows)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as out:
            json.dump(result, out, indent=2)
        return canvas, result, out.name

    gr.Interface(preview, [gr.Image(type="pil", label="原图"), gr.Slider(0,1,value=.5,label="置信度阈值")],
                 [gr.Image(label="检测框"), gr.JSON(label="检测统计"), gr.File(label="导出 JSON")],
                 title="气象站环境目标检测").launch(share=False)


if __name__ == "__main__":
    main()
