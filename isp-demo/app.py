"""Interactive ISP: pick a sample (or upload a 16-bit Bayer PNG) and step through the stages.

    python app.py
"""
import glob

import cv2
import gradio as gr
import numpy as np

from isp import STAGES, run

SAMPLES = sorted(glob.glob("samples/*_raw.png"))


def process(sample, upload, stage, demosaic, wb):
    raw = cv2.imread(upload if upload else sample, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        raise gr.Error("Please give a single-channel 16-bit Bayer (RGGB) PNG.")
    raw = raw[: raw.shape[0] // 2 * 2, : raw.shape[1] // 2 * 2]
    stages, gains = run(raw, demosaic, wb)
    name, img = stages[int(stage)]
    ref_path = (sample or "").replace("_raw.png", "_reference.jpg")
    ref = cv2.imread(ref_path) if not upload else None
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB) if ref is not None else None
    info = f"**{name}** · white-balance gains R {gains[0]:.2f}, G {gains[1]:.2f}, B {gains[2]:.2f}"
    return img, ref, info


with gr.Blocks(title="Build-Your-Own ISP") as demo:
    gr.Markdown("# Build-Your-Own ISP\nMove the slider to watch a RAW sensor image become a photo.")
    with gr.Row():
        sample = gr.Dropdown(SAMPLES, value=SAMPLES[0] if SAMPLES else None, label="Sample RAW")
        upload = gr.File(label="...or upload a 16-bit Bayer RGGB PNG", type="filepath")
    stage = gr.Slider(0, len(STAGES) - 1, value=len(STAGES) - 1, step=1, label="Stage: 0 RAW · 1 black level · 2 demosaic · 3 white balance · 4 gamma")
    with gr.Row():
        demosaic = gr.Radio(["bilinear", "opencv"], value="bilinear", label="Demosaic")
        wb = gr.Radio(["gray_world", "white_patch"], value="gray_world", label="White balance")
    info = gr.Markdown()
    with gr.Row():
        out = gr.Image(label="ISP output")
        ref = gr.Image(label="Reference (camera JPEG)")
    inputs = [sample, upload, stage, demosaic, wb]
    for c in inputs:
        c.change(process, inputs, [out, ref, info])
    demo.load(process, inputs, [out, ref, info])

if __name__ == "__main__":
    demo.launch()
