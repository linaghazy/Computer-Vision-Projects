"""Leaf-disease demo.  Run:  python 07-leaf-disease-classifier/app.py   (also deployable to Hugging Face Spaces).

Upload a leaf photo -> top-3 predictions with confidence + a Grad-CAM heat map showing WHERE the model looked.
Needs models/leaf_model.keras and models/classes.json (created by the notebook).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "src")]

import gradio as gr  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

from common.dl import gradcam, overlay_heatmap  # noqa: E402

MODEL_PATH, CLASSES_PATH = HERE / "models" / "leaf_model.keras", HERE / "models" / "classes.json"
_model, _classes = None, None


def _load():
    global _model, _classes
    if _model is None:
        if not MODEL_PATH.exists():
            raise gr.Error("Model not found. Run the notebook first (it saves models/leaf_model.keras).")
        _model = keras.saving.load_model(MODEL_PATH)
        _classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return _model, _classes


def predict(image):
    if image is None:
        return None, {}
    model, classes = _load()
    img = np.asarray(image).astype(np.uint8)[..., :3]
    cam, idx, probs = gradcam(model, img)
    top = np.argsort(probs)[::-1][:3]
    return overlay_heatmap(img, cam), {classes[i].replace("_", " "): float(probs[i]) for i in top}


with gr.Blocks(title="Leaf disease classifier") as demo:
    gr.Markdown("# Crop leaf-disease classifier\nUpload a leaf photo. The heat map (Grad-CAM) shows which parts of the leaf "
                "the model used for its decision - if it highlights the background, do not trust the prediction.")
    with gr.Row():
        inp = gr.Image(label="Leaf photo", type="numpy")
        cam = gr.Image(label="Where the model looked (Grad-CAM)")
        lab = gr.Label(num_top_classes=3, label="Prediction")
    gr.Button("Diagnose").click(predict, inp, [cam, lab])

if __name__ == "__main__":
    demo.launch()
