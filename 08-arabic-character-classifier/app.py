"""Draw-a-letter demo.  Run:  python 08-arabic-character-classifier/app.py

Draw an Arabic letter with your mouse/finger -> predicted letter + confidence + top-3.
Needs models/arabic_cnn.keras and models/meta.json (created by the notebook).
Scope: single CHARACTER classification (not full word OCR).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "src")]

import gradio as gr  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

from arabic_data import CLASS_LABELS, LETTERS, preprocess_drawing  # noqa: E402

_model, _meta = None, None


def _load():
    global _model, _meta
    if _model is None:
        mp = HERE / "models" / "arabic_cnn.keras"
        if not mp.exists():
            raise gr.Error("Model not found. Run the notebook first (it saves models/arabic_cnn.keras).")
        _model = keras.saving.load_model(mp)
        _meta = json.loads((HERE / "models" / "meta.json").read_text(encoding="utf-8"))
    return _model, _meta


def _canvas_to_array(c):
    if c is None:
        return None
    if isinstance(c, dict):                                  # Sketchpad / ImageEditor value
        c = c.get("composite", c.get("image"))
    return None if c is None else np.asarray(c)


def predict(canvas):
    arr = _canvas_to_array(canvas)
    if arr is None:
        return "", {}
    model, meta = _load()
    x = preprocess_drawing(arr, light_background=meta["light_background"])
    if x is None:
        return "Draw a letter first", {}
    p = model.predict(x, verbose=0)[0]
    top = np.argsort(p)[::-1][:3]
    labels = meta.get("classes") or CLASS_LABELS
    return f"## {labels[top[0]]}   ({p[top[0]] * 100:.0f}% sure)", {labels[i]: float(p[i]) for i in top}


with gr.Blocks(title="Arabic character classifier") as demo:
    gr.Markdown("# Draw an Arabic letter\nDraw one isolated letter, big and centred, then press **Recognise**.")
    with gr.Row():
        pad = gr.Sketchpad(label="Draw here", type="numpy", image_mode="RGBA") if hasattr(gr, "Sketchpad") \
            else gr.ImageEditor(label="Draw here", type="numpy")
        with gr.Column():
            big = gr.Markdown()
            lab = gr.Label(num_top_classes=3, label="Top-3")
    gr.Button("Recognise").click(predict, pad, [big, lab])

if __name__ == "__main__":
    demo.launch()
