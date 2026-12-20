"""Chest X-ray screening demo (EDUCATIONAL ONLY).  Run:  python 11-medical-xray-screening/app.py
Needs models/xray_model.keras + models/classes.json (created by the notebook)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "src")]

import gradio as gr  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

from common.dl import gradcam, overlay_heatmap  # noqa: E402
from xray import DISCLAIMER  # noqa: E402

_m = None


def _load():
    global _m
    if _m is None:
        mp = HERE / "models" / "xray_model.keras"
        if not mp.exists():
            raise gr.Error("Model not found. Run the notebook first (it saves models/xray_model.keras).")
        classes = json.loads((HERE / "models" / "classes.json").read_text(encoding="utf-8"))
        _m = (keras.saving.load_model(mp), classes)
    return _m


def predict(image, threshold):
    if image is None:
        return None, "", {}
    model, classes = _load()
    pos = classes.index("PNEUMONIA") if "PNEUMONIA" in classes else 1
    img = np.asarray(image).astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3]
    cam, _, probs = gradcam(model, img, class_idx=pos)
    p = float(probs[pos])
    verdict = (f"### Model output: **{'abnormal pattern (pneumonia-like)' if p >= threshold else 'no abnormal pattern found'}**  \n"
               f"P(pneumonia) = {p:.2f}  at threshold {threshold:.2f}\n\n*{DISCLAIMER}*")
    return overlay_heatmap(img, cam), verdict, {classes[i]: float(probs[i]) for i in range(len(classes))}


with gr.Blocks(title="Chest X-ray screening (educational)") as demo:
    gr.Markdown(f"# Chest X-ray screening classifier\n> **{DISCLAIMER}**")
    with gr.Row():
        inp = gr.Image(label="Chest X-ray", type="numpy")
        cam = gr.Image(label="Where the model looked (Grad-CAM)")
    thr = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Decision threshold (lower = fewer missed cases, more false alarms)")
    out_md, out_lab = gr.Markdown(), gr.Label(label="Class probabilities")
    gr.Button("Analyse").click(predict, [inp, thr], [cam, out_md, out_lab])

if __name__ == "__main__":
    demo.launch()
