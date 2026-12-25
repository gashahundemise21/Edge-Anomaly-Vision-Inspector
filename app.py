"""Web demo: upload a photo, see the verdict and the heatmap.

Run `edge-inspector export <category>` first; every exported model appears in the menu.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import gradio as gr

from edge_inspector.runtime import Inspector, overlay


@lru_cache(maxsize=4)
def load(path: str) -> Inspector:
    return Inspector(path)


def inspect(image, model_path):
    if image is None:
        raise gr.Error("Add a photo first.")
    result = load(model_path)(image)
    verdict = "Defect found" if result.is_defective else "Looks good"
    text = f"## {verdict}\nScore **{result.score:.2f}**, alarm threshold {result.threshold:.2f}"
    return text, overlay(image, result.heatmap, result.threshold)


def build(models: Path):
    paths = sorted(models.glob("**/*.onnx"))
    if not paths:
        raise SystemExit(f"No .onnx files in {models}. Run: edge-inspector export bottle")
    choices = [(str(p.relative_to(models).with_suffix("")), str(p)) for p in paths]
    with gr.Blocks(title="Edge Anomaly Inspector") as demo:
        gr.Markdown("# Edge Anomaly Inspector\nTrained on good parts only. Runs on the CPU.")
        model = gr.Dropdown(choices, value=choices[0][1], label="Model (product type)")
        with gr.Row():
            image = gr.Image(type="numpy", label="Photo", image_mode="RGB")
            heatmap = gr.Image(label="Heatmap (white outline = above threshold)")
        verdict = gr.Markdown()
        gr.Button("Inspect", variant="primary").click(inspect, [image, model], [verdict, heatmap])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build(args.models).launch(server_name="127.0.0.1", server_port=args.port)
